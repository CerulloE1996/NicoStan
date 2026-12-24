##
## ==== R_fn_time_burnin_and_sampling_layouts_of_Stan_model_on_each_math_backend.R ===============================
##
## ---- The fastest burn-in layout AND the fastest sampling layout of a Stan model (NicoStan's N / chunk_size data
##      contract for reduce_sum_static), separately for each math backend (Stan math, AVX2 and AVX-512) and
##      each N, with Paper 1's method -
##
## For each math backend and N:
##   (1) the model's library (built beforehand: a library that is missing, or older than its .stan file, stops the
##       timings at once; nothing is compiled here) is initialised with the arguments of its build;
##   (2) M_bytes/chain (the full data as one piece) gives Paper 1's equations' N_chunks
##       (fn_compute_sampling_num_chunks_for_CPUs_of_this_process()) for each number of threads per chain;
##   (3) the seconds of one lp_grad call give the leapfrog steps (L = 10) and the iterations of each timed call
##       (about target_seconds_of_timed_call; fn_L_and_N_iter_of_each_timed_call_from_seconds_per_lp_grad_call());
##   (4) the sampling layouts (n_chains_sampling chains; N_threads/chain from threads_per_chain_of_sampling_grid,
##       at most n_CPUs / n_chains_sampling): the N_chunks of num_chunks_of_each_listed_N for the case's N (the
##       list of the next listed N up; the largest listed N's list above it), at least N_threads/chain, doubled
##       again while the largest timed is within 10% of the fastest;
##       each timed by NicoStan's one-call timing in the sampler of the sampling phase (untimed, then timed
##       iterations in one C++ call, timed by the chains' own seconds;
##       fn_time_sampling_of_Stan_model_for_each_layout());
##   (5) the burn-in layouts (n_chains_burnin chains; N_threads/chain from threads_per_chain_of_burnin_grid, at
##       most n_CPUs / n_chains_burnin, i.e. WCP and chunking): the same N_chunks as the sampling layouts, each
##       timed in NicoStan's persistent burn-in worker,
##       whose chains wait for each other at every iteration, as in the burn-in
##       (fn_time_burnin_iteration_for_each_num_chunks(), one untimed iteration first).
## A library built with auto_chunking = TRUE is given each layout's N_chunks by nico_chunked_var_set(), its
## model's reduce_sum, if it has one, the same N_chunks (auto-chunking alone: 1 thread per chain), in both phases.
## Every one-chunk layout of a library built with auto_chunking = TRUE is timed on the cell's stock library instead
## (the same .stan file and build record, built with auto_chunking = FALSE: <stem of the .stan file>_model.so, the
## library the cell's stock-Stan standard is timed on), in both phases: one chunk is no chunking, and the
## auto-chunking library's own cost at one chunk (its var type, storage and deserializer) cannot be taken out from
## inside that library, so a cell is never slower than stock Stan where its best layout is one chunk. Every row
## says which library ran its layout (library_of_the_one_chunk_layout, md5_of_the_library_that_ran_the_layout and
## library_that_ran_the_layout); timing_library_md5 stays the md5 of the cell's own library.
## one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library = FALSE (or the option
## NicoStan.one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library = FALSE) times them on the
## auto-chunking library itself, as before.
## phases_to_time = "sampling" times the sampling layouts only (the preliminary AVX check: each math backend's own
## optimal sampling N_chunks); the real benchmarks time both phases (the default).
## Layouts are ranked by the total speed TP_iter = N_chains N_iter / T_e (iterations per second over all
## chains; 1 / the seconds per draw over all chains). The counter snapshots (e.g. of Paper 1's pmc_stat) are taken
## just before and just after each timed call when fn_snapshot_hardware_counters is given. One CSV row is written
## per layout, as soon as it is timed. Complete layout and search wall durations are recorded separately from
## the timed interval. The elapsed budget is checked between layouts; a call already running is not interrupted.
## With dry_run = TRUE, only the libraries, data and planned layouts are checked (nothing is built or timed).
##
##
##
##
#### ---- The one chunk search: the next N_chunks of a chunk search ----------------------------------------------
#' The next N_chunks of the chunk search: the one chunk search of NicoStan, BayesMVP and their runners
#'
#' Paper 1's chunk search, from the equations' N_chunks X. X/2, X and 2X are timed first (first_num_chunks). X/2 or 2X
#' the fastest goes on in that ONE direction; X the fastest goes on towards the faster of X/2 and 2X. It goes one
#' count at a time (the smallest count timed halved, or the largest doubled), and the search ends only once the two
#' outermost counts past the fastest, in that direction, are BOTH at least 10% slower than the fastest timed (a count
#' slower by less than 10% never ends it). A count that failed (NA seconds) counts as slower than any. The fastest
#' timed is then taken. Every count stays within [fewest_num_chunks,
#' most_num_chunks]. Every chunk search calls it: the E5 runners' (in this file), $sample()'s and BayesMVP's
#' (fn_search_threads_per_chain_and_num_chunks_by_doubling_and_halving() and
#' fn_check_num_chunks_by_doubling_and_halving()) and the BayesMVP layout runner's.
#'
#' @param num_chunks_timed The N_chunks of the search timed so far: the first counts and every count after them.
#' @param seconds_of_each_num_chunks_timed Their seconds (lower is faster), in the same order.
#' @param first_num_chunks The first counts: X/2, X and 2X, those within the bounds.
#' @param fewest_num_chunks,most_num_chunks The bounds of every count.
#' @return The next N_chunks to time, or NA once the search has ended.
#' @export
fn_next_num_chunks_of_the_chunk_search <-  function(num_chunks_timed,
                                                     seconds_of_each_num_chunks_timed,
                                                     first_num_chunks,
                                                     fewest_num_chunks,
                                                     most_num_chunks) {

        if (length(first_num_chunks) < 2) return(NA)
        ## (a count that failed, NA seconds, is slower than any)
        seconds_of_each_num_chunks_timed[is.na(seconds_of_each_num_chunks_timed)] <-  Inf
        in_first <-  num_chunks_timed %in% first_num_chunks
        seconds_of_the_first <-  seconds_of_each_num_chunks_timed[in_first]
        counts_of_the_first <-  num_chunks_timed[in_first]
        fastest_first_count <-  counts_of_the_first[which.min(seconds_of_the_first)]
        ## (the search's ONE direction: towards 2X or X/2 when it is the fastest first count; X the fastest, towards
        ##  the faster of X/2 and 2X)
        seconds_of_the_largest_first <-  min(seconds_of_the_first[counts_of_the_first == max(first_num_chunks)], Inf)
        seconds_of_the_smallest_first <-  min(seconds_of_the_first[counts_of_the_first == min(first_num_chunks)], Inf)
        doubling <-  if (isTRUE(fastest_first_count == max(first_num_chunks))) TRUE else
                     if (isTRUE(fastest_first_count == min(first_num_chunks))) FALSE else
                     (seconds_of_the_largest_first <= seconds_of_the_smallest_first)
        next_count <-  if (doubling) 2 * max(num_chunks_timed) else floor(min(num_chunks_timed) / 2)
        if (isTRUE(next_count > most_num_chunks) || isTRUE(next_count < fewest_num_chunks)) next_count <-  NA
        ## (the search ends only once the two outermost counts timed in its direction, past the fastest, are BOTH at
        ##  least 10% slower than the fastest timed (the peak); a count slower by less than 10% never ends it. The
        ##  fastest is taken)
        fastest_so_far <-  which.min(seconds_of_each_num_chunks_timed)
        seconds_of_the_peak <-  seconds_of_each_num_chunks_timed[fastest_so_far]
        past_the_fastest <-  if (doubling) num_chunks_timed > num_chunks_timed[fastest_so_far] else
                                           num_chunks_timed < num_chunks_timed[fastest_so_far]
        counts_past_the_fastest <-  num_chunks_timed[past_the_fastest]
        seconds_past_the_fastest <-  seconds_of_each_num_chunks_timed[past_the_fastest]
        ## (the two outermost counts in the search's direction: the two largest when doubling, the two smallest when
        ##  halving)
        outermost_two <-  utils::head(order(counts_past_the_fastest, decreasing = doubling), 2)
        if ((length(outermost_two) == 2) &&
            all(seconds_past_the_fastest[outermost_two] >= 1.1 * seconds_of_the_peak)) next_count <-  NA
        return(next_count)

}
##
##
#### ---- the timings ------------------------------------------------------------------------------------------
#' Fastest burn-in and sampling layouts of a Stan model, for each math backend and N, with Paper 1's method
#'
#' @param arguments_of_build_of_each_math_backend A named list (e.g. Stan, AVX2, AVX512) of the arguments with
#'   which each backend's library was built: Stan_model_file_path, Stan_cpp_user_header, make_args and
#'   stanc_args.
#' @param Stan_data_list_of_each_N A named list (names: N) of the Stan data lists (made beforehand).
#' @param output_file The CSV file (one row per layout; rows are appended).
#' @param n_CPUs The CPUs of the timings (default: those of this process).
#' @param n_chains_burnin The burn-in chains (default 4).
#' @param n_chains_sampling The sampling chains, the same at every N_threads/chain of the sampling grid.
#' @param threads_per_chain_of_sampling_grid The N_threads/chain of the sampling layouts (those with
#'   n_chains_sampling x N_threads/chain <= n_CPUs are timed).
#' @param threads_per_chain_of_burnin_grid The N_threads/chain of the burn-in layouts (those with
#'   n_chains_burnin x N_threads/chain <= n_CPUs are timed).
#' @param phases_to_time The phases whose layouts are timed: "sampling" and / or "burnin" (default both; the
#'   preliminary AVX check uses "sampling" only).
#' @param num_chunks_of_each_listed_N A named list (names: N) of the N_chunks of the grids at each listed N; a
#'   case's N takes the list of the next listed N up, and an N above the largest listed N takes its list.
#' @param fewest_num_chunks_of_grid The fewest N_chunks of every grid (default 1: the unchunked layouts too).
#' @param L_preferred The leapfrog steps of each iteration (default 10).
#' @param L_may_be_lowered_when_the_fewest_iterations_last_longer_than_the_target Default TRUE; FALSE keeps
#'   L_preferred for every math backend (the ground truth: speeds compared at the same L).
#' @param target_seconds_of_timed_call Default 0.2.
#' @param minimum_seconds_of_timed_call Each timed call lasts at least this (default 0: no minimum); a shorter one
#'   is timed again with more iterations, which the case's later layouts of that phase then use.
#' @param predicted_seconds_of_setup_of_each_layout The start-up of each layout's timing, for the prediction
#'   (default 0.3).
#' @param most_minutes_of_everything Default 60.
#' @param fn_snapshot_hardware_counters A function without arguments that snapshots the counters and returns the
#'   number of its snapshot (default NULL: none).
#' @param dry_run TRUE: checks and prediction only (default FALSE).
#' @param initial_values_of_the_chains_of_each_N A named list (names: N) of the starting values of the sampling
#'   chains, as initial_values_of_the_chains of fn_time_sampling_of_Stan_model_for_each_layout() (default NULL:
#'   its default); the burn-in layouts use the first n_chains_burnin of them.
#' @param n_nuisance_owned_by_NicoStan_of_each_N For libraries in NicoStan's nuisance-block form: a named list
#'   (names: N) of the size of the nuisance block that NicoStan samples (default NULL: no such library).
#' @param names_of_the_nuisance_blocks_of_a_regular_library For libraries NOT in NicoStan's nuisance-block form:
#'   the names of the model's nuisance blocks (e.g. "w"), as declared in its parameters block, or NULL (the first
#'   declaration, as before). The named blocks must be the library's first unconstrained coordinates (a regular
#'   library cannot reorder them); their size is read from the library's own unconstrained names and given to
#'   initialise_model() as n_nuisance_override, so that nothing is rewritten or rebuilt.
#' @param nuisance_metric_of_the_sampling_timings nuisance_metric_of_the_timings of
#'   fn_time_sampling_of_Stan_model_for_each_layout(): "identity" (default) or "diagonal".
#' @param L_of_the_untimed_warm_up_iteration The leapfrog steps of each layout's untimed iteration before its
#'   only starts the threads, builds the tapes and touches the memory). Saved in every row.
#' @param seconds_of_the_short_call_that_screens_each_layout The seconds of a short timed call that every chunked
#'   layout gets first (default 0: none, every layout gets the full timed call). A layout whose short call is more
#'   than fraction_slower_than_the_fastest_so_far_above_which_a_layout_keeps_its_short_call_only slower than the
#'   fastest full call so far of its phase, N and math backend keeps its short call (its row says so); every other
#'   layout, and every unchunked layout, gets the full timed call.
#' @param fraction_slower_than_the_fastest_so_far_above_which_a_layout_keeps_its_short_call_only Default 0.3
#'   iteration (over every chain count timed so far in this R process). Every row of a layout that had a short
#'   call saves its measure (seconds per draw over all chains for sampling, seconds per iteration for burn-in).
#' @param one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library TRUE (default, or the option
#'   NicoStan.one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library): every one-chunk layout of
#'   a library built with auto_chunking = TRUE is timed on the cell's stock library (the same .stan file and build
#'   record, auto_chunking = FALSE), which must be built beforehand; FALSE: on the auto-chunking library itself.
#' @return The data frame of every layout timed (invisibly), or the prediction when dry_run = TRUE.
#' @noRd
fn_time_burnin_and_sampling_layouts_of_Stan_model_on_each_math_backend <-  function(
        arguments_of_build_of_each_math_backend,
        Stan_data_list_of_each_N,
        output_file,
        n_CPUs,
        n_chains_burnin,
        n_chains_sampling,
        threads_per_chain_of_sampling_grid,
        threads_per_chain_of_burnin_grid,
        phases_to_time,
        num_chunks_of_each_listed_N,
        most_num_chunks_of_grid,
        fewest_num_chunks_of_grid,
        L_preferred,
        L_may_be_lowered_when_the_fewest_iterations_last_longer_than_the_target,
        target_seconds_of_timed_call,
        minimum_seconds_of_timed_call,
        predicted_seconds_of_setup_of_each_layout,
        most_minutes_of_everything,
        fn_snapshot_hardware_counters,
        dry_run,
        initial_values_of_the_chains_of_each_N,
        maximum_seconds_of_each_sampling_timed_call,
        n_nuisance_owned_by_NicoStan_of_each_N,
        names_of_the_nuisance_blocks_of_a_regular_library,
        nuisance_metric_of_the_sampling_timings,
        seconds_of_the_short_call_that_screens_each_layout,
        fraction_slower_than_the_fastest_so_far_above_which_a_layout_keeps_its_short_call_only,
        L_of_the_untimed_warm_up_iteration,
        mode_of_the_timings,
        ## (a one-chunk layout of an auto-chunked library timed on the cell's stock library; see above)
        ## (one chunk is still chunked: by default a one-chunk layout of an auto-chunked library runs on that library
        ##  itself, never on the stock library)
        # one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library  =  getOption(
        #       "NicoStan.one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library", TRUE),
        one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library  =  getOption(
              "NicoStan.one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library", FALSE),
        fewest_seconds_of_each_ground_truth_timed_call,
        most_seconds_of_each_ground_truth_timed_call,
        most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step,
        sampling_counts_of_the_check
) {

        wall_start_of_the_search <-  proc.time()[["elapsed"]]
        ## (the fewest leapfrog steps of a timed call; every row is saved as seconds_per_leapfrog_step only)
        minimum_L <-  1L
        L_preferred <-  max(minimum_L, L_preferred)
        ## (the nuisance_params and .stan file a library is built from: a library built with auto_chunking = TRUE
        ##  of a model with no reduce_sum or map_rect has its named nuisance blocks held by NicoStan inside the
        ##  chunks, from the copy of its .stan file with them declared first)
        fn_nuisance_params_and_file_of_the_library <-  function(arguments_of_build) {

              ## (no named nuisance blocks, but parameter blocks of more than 48 values held in the chunks and sampled as
              ##  main parameters: initialise_model() built the library from the copy of the .stan file with them
              ##  declared first, so that copy is the library's file, with no nuisance_params)
              file_with_the_held_blocks_first <-  sub(pattern      = "(_nuisance_first)?[.]stan$",
                                                      replacement  = "_nuisance_first.stan",
                                                      x            = arguments_of_build$Stan_model_file_path)
              if (isTRUE(arguments_of_build$auto_chunking) &&
                  length(names_of_the_nuisance_blocks_of_a_regular_library) == 0 &&
                  file.exists(file_with_the_held_blocks_first) &&
                  ## (the copy only when its own library of the engine in use was built)
                  file.exists(R_fn_library_of_Stan_model_file(model_file     = file_with_the_held_blocks_first,
                                                              auto_chunking  = TRUE))) {
                    return(list(nuisance_params       = NULL,
                                Stan_model_file_path  = file_with_the_held_blocks_first))
              }
              if (!isTRUE(arguments_of_build$auto_chunking) ||
                  length(names_of_the_nuisance_blocks_of_a_regular_library) == 0 ||
                  R_fn_Stan_model_calls_reduce_sum_or_map_rect(
                        Stan_model_file_path  = arguments_of_build$Stan_model_file_path,
                        stanc_args            = arguments_of_build$stanc_args)) {
                    return(list(nuisance_params       = NULL,
                                Stan_model_file_path  = arguments_of_build$Stan_model_file_path))
              }
              return(list(nuisance_params       = names_of_the_nuisance_blocks_of_a_regular_library,
                          Stan_model_file_path  = sub(pattern      = "(_nuisance_first)?[.]stan$",
                                                      replacement  = "_nuisance_first.stan",
                                                      x            = arguments_of_build$Stan_model_file_path)))

        }
        ## (the cell's stock library: the library of the record's own .stan file built with auto_chunking = FALSE,
        ##  <stem of the .stan file>_model.so, the library on which the cell's stock-Stan standard is timed, with the
        ##  same build record; built beforehand, nothing is compiled here. A stock library that is missing, or older
        ##  than its .stan file, is never used: the one-chunk layouts then run on the auto-chunking library, each
        ##  of their rows saying why (library_of_the_one_chunk_layout), and the log says so in red at the start)
        fn_stock_library_of_the_auto_chunked_cell <-  function(arguments_of_build) {

              stock_so_file <-  R_fn_library_of_Stan_model_file(model_file     =
                                                                      arguments_of_build$Stan_model_file_path,
                                                                auto_chunking  = FALSE)
              why_it_is_not_used <-  NA_character_
              if (!file.exists(stock_so_file)) {
                    why_it_is_not_used <-  "stock_library_missing"
              } else if (file.info(stock_so_file)$mtime <
                         file.info(arguments_of_build$Stan_model_file_path)$mtime) {
                    why_it_is_not_used <-  "stock_library_older_than_its_stan_file"
              }
              return(list(stock_so_file       = stock_so_file,
                          why_it_is_not_used  = why_it_is_not_used))

        }
        ## (the cell's stock library initialised as the cell's stock-Stan standard is: auto_chunking = FALSE, the
        ##  record's own .stan file, the nuisance blocks of a regular library, never rebuilt; it has the same
        ##  unconstrained parameters as the cell's own library, or the timings stop)
        fn_init_object_of_the_stock_library_of_the_auto_chunked_cell <-  function(
                arguments_of_build,
                Stan_data_list_of_the_set_up,
                N,
                n_nuisance_owned_by_NicoStan,
                init_object_of_the_cell,
                math_backend) {

              stock_so_file <-  fn_stock_library_of_the_auto_chunked_cell(
                                      arguments_of_build = arguments_of_build)$stock_so_file
              stock_so_file_mtime_before <-  file.info(stock_so_file)$mtime
              fn_initialise_the_stock_library <-  function(n_nuisance_override,
                                                           names_of_the_nuisance_blocks) {

                    return(initialise_model( Model_type            = "Stan",
                                             sample_nuisance       = TRUE,
                                             Stan_data_list        = Stan_data_list_of_the_set_up,
                                             N                     = N,
                                             Stan_model_file_path  = arguments_of_build$Stan_model_file_path,
                                             Stan_cpp_user_header  = arguments_of_build$Stan_cpp_user_header,
                                             stanc_args            = arguments_of_build$stanc_args,
                                             make_args             = arguments_of_build$make_args,
                                             auto_chunking         = FALSE,
                                             compile               = TRUE,
                                             n_nuisance_override   = n_nuisance_override,
                                             nuisance_params       = NULL,
                                             names_of_the_nuisance_blocks_of_a_regular_library  =
                                                   names_of_the_nuisance_blocks,
                                             stream = NULL,
                                             model_args_list = NULL,
                                             force_recompile = FALSE,
                                             cmdstanr_model_fit_obj = NULL,
                                             Stan_cpp_flags = NULL,
                                             Stan_model_math_functions = "Stan_math",
                                             BayesMVP_AVX_headers_folder = NULL))

              }
              init_object_of_the_stock_library <-  fn_initialise_the_stock_library(
                    n_nuisance_override           = if (n_nuisance_owned_by_NicoStan > 0)
                                                          n_nuisance_owned_by_NicoStan else NULL,
                    names_of_the_nuisance_blocks  = if (n_nuisance_owned_by_NicoStan > 0) NULL else
                                                          names_of_the_nuisance_blocks_of_a_regular_library)
              ## (a regular library: its named nuisance blocks must be its first unconstrained coordinates, and
              ##  their size, from its own unconstrained names, is its n_nuisance, as for the cell's own library
              ##  below)
              if ((n_nuisance_owned_by_NicoStan == 0) &&
                  !is.null(names_of_the_nuisance_blocks_of_a_regular_library)) {
                    unconstrained_names <-  init_object_of_the_stock_library$bs_model$param_unc_names()
                    is_nuisance_coordinate <-  rep(FALSE, length(unconstrained_names))
                    for (name_of_block in names_of_the_nuisance_blocks_of_a_regular_library) {
                          is_nuisance_coordinate <-  is_nuisance_coordinate |
                                                     (unconstrained_names == name_of_block) |
                                                     substr(unconstrained_names, 1, nchar(paste0(name_of_block, "."))) == paste0(name_of_block, ".") |
                                                     substr(unconstrained_names, 1, nchar(paste0(name_of_block, ":"))) == paste0(name_of_block, ":")
                    }
                    n_nuisance_named <-  sum(is_nuisance_coordinate)
                    if (!identical(which(is_nuisance_coordinate), seq_len(n_nuisance_named))) {
                          stop(paste0(math_backend, ", N = ", N, ": the nuisance blocks ",
                                      paste(names_of_the_nuisance_blocks_of_a_regular_library, collapse = ", "),
                                      " are not the first unconstrained coordinates of the stock library ",
                                      stock_so_file, "."))
                    }
                    if (n_nuisance_named != init_object_of_the_stock_library$n_nuisance) {
                          init_object_of_the_stock_library <-  fn_initialise_the_stock_library(
                                n_nuisance_override           = n_nuisance_named,
                                names_of_the_nuisance_blocks  = NULL)
                    }
              }
              if (!identical(file.info(stock_so_file)$mtime, stock_so_file_mtime_before)) {
                    stop(paste0(math_backend, ": the stock library ", stock_so_file, " was rebuilt by ",
                                "initialise_model(); build it beforehand with the same arguments."))
              }
              if (!identical(normalizePath(init_object_of_the_stock_library$model_so_file),
                             normalizePath(stock_so_file))) {
                    stop(paste0(math_backend, ", N = ", N, ": initialise_model() loaded ",
                                init_object_of_the_stock_library$model_so_file, ", not the stock library ",
                                stock_so_file, "."))
              }
              n_unconstrained_of_the_stock_library <-  init_object_of_the_stock_library$n_params_main +
                                                       init_object_of_the_stock_library$n_nuisance
              n_unconstrained_of_the_cell <-  init_object_of_the_cell$n_params_main +
                                              init_object_of_the_cell$n_nuisance
              if (!isTRUE(n_unconstrained_of_the_stock_library == n_unconstrained_of_the_cell)) {
                    stop(paste0(math_backend, ", N = ", N, ": the stock library ", stock_so_file, " has ",
                                n_unconstrained_of_the_stock_library, " unconstrained parameters, the cell's ",
                                "library ", init_object_of_the_cell$model_so_file, " ", n_unconstrained_of_the_cell,
                                "."))
              }
              message(colourise(paste0(math_backend, ", N = ", N, ": one-chunk layouts timed on the stock ",
                                       "library ", stock_so_file, " (md5 ",
                                       unname(tools::md5sum(stock_so_file)), "; ",
                                       init_object_of_the_stock_library$n_params_main, " main parameters, ",
                                       init_object_of_the_stock_library$n_nuisance, " nuisance; the cell's ",
                                       "library: ", init_object_of_the_cell$n_params_main, " main, ",
                                       init_object_of_the_cell$n_nuisance, " nuisance)"), "cyan",
                                bg = NULL))
              return(init_object_of_the_stock_library)

        }
        ##
        ## ---- (1) every library exists and is newer than its .stan file (nothing is compiled here):
        ##
        for (math_backend in names(arguments_of_build_of_each_math_backend)) {
              stan_file <-  arguments_of_build_of_each_math_backend[[math_backend]]$Stan_model_file_path
              ## (an AUTO-CHUNKING library is built from the cell's own .stan file, auto_chunking = TRUE in its
              ##  record; a copy of the .stan file named _auto_chunked is the withdrawn route)
              if (grepl("_auto_chunked[.]stan$", stan_file)) {
                    stop(paste0(math_backend, ": ", stan_file, " is a copy of a Stan file; build the ",
                                "AUTO-CHUNKING library from the cell's own .stan file (auto_chunking = TRUE)."))
              }
              library_is_auto_chunked <-  isTRUE(arguments_of_build_of_each_math_backend[[
                                                         math_backend]]$auto_chunking)
              nuisance_params_and_file <-  fn_nuisance_params_and_file_of_the_library(
                                                 arguments_of_build =
                                                       arguments_of_build_of_each_math_backend[[math_backend]])
              so_file <-  R_fn_library_of_Stan_model_file(model_file     =
                                                                nuisance_params_and_file$Stan_model_file_path,
                                                          auto_chunking  = library_is_auto_chunked)
              if (!file.exists(stan_file) || !file.exists(so_file)) {
                    stop(paste0(math_backend, ": the library ", so_file, " (or its .stan file) is missing; ",
                                "build it first, on the CPUs not used for timings."))
              }
              if (file.info(so_file)$mtime < file.info(stan_file)$mtime) {
                    stop(paste0(math_backend, ": the library ", so_file, " is older than its .stan file; build ",
                                "it again first."))
              }
              ## (an AUTO-CHUNKING library: its build arguments say whether its reduce_sum is on as well, both
              ##  then taking the layout's num_chunks; AUTO-CHUNKING alone has no WCP, so 1 thread per chain, in
              ##  both phases)
              if (library_is_auto_chunked) {
                    with_reduce_sum <-  arguments_of_build_of_each_math_backend[[
                                              math_backend]]$auto_chunking_with_reduce_sum
                    if (!(isTRUE(with_reduce_sum) || isFALSE(with_reduce_sum))) {
                          stop(paste0(math_backend, ": the AUTO-CHUNKING library ", so_file, " needs ",
                                      "auto_chunking_with_reduce_sum (TRUE or FALSE) in its build arguments."))
                    }
                    if (isFALSE(with_reduce_sum) && any(c(threads_per_chain_of_sampling_grid,
                                                          threads_per_chain_of_burnin_grid) != 1)) {
                          stop(paste0(math_backend, ": AUTO-CHUNKING alone has no WCP: 1 thread per chain only."))
                    }
              }
              ## (an AUTO-CHUNKING library whose one-chunk layouts are timed on the cell's stock library: a stock
              ##  library that is missing, or older than its .stan file, is said here, in red, before anything is
              ##  timed)
              if (library_is_auto_chunked && isTRUE(
                        one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library)) {
                    stock_library <-  fn_stock_library_of_the_auto_chunked_cell(
                                            arguments_of_build = arguments_of_build_of_each_math_backend[[math_backend]])
                    if (!is.na(stock_library$why_it_is_not_used)) {
                          message(colourise(paste0(math_backend, ": the stock library ", stock_library$stock_so_file,
                                                   " is not used (", stock_library$why_it_is_not_used, "): the ",
                                                   "one-chunk layouts run on the auto-chunking library ", so_file,
                                                   ", and their rows say so; build the stock library (auto_chunking",
                                                   " = FALSE, the same build record) to time them on it."), "red",
                                            bg = NULL))
                    }
              }
        }
        if (!(isTRUE(one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library) ||
                  isFALSE(one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library))) stop("isTRUE(one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library) || isFALSE(one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library) is not TRUE")
        for (N_name in names(Stan_data_list_of_each_N)) {
              ## (the N of each data list is its name: NicoStan reads no variable of the data by name)
              if (!all(is.finite(as.numeric(N_name)))) stop("is.finite(as.numeric(N_name)) is not TRUE")
              if (!all(as.numeric(N_name) >= 1)) stop("as.numeric(N_name) >= 1 is not TRUE")
        }
        ##
        ## ---- The N_chunks of a layout's grid ---------------------------------------------------------------------------------------
        ##
        ## (the list of the case's N in num_chunks_of_each_listed_N - the next listed N up, the largest listed N's
        ##  list above it - with at least one chunk per thread, at least fewest_num_chunks_of_grid chunks, and
        ##  never more chunks than N; the doublings past its largest come in the loops below)
        fn_num_chunks_of_grid <-  function(threads_per_chain,
                                           N_of_the_case) {

              listed_N <-  as.numeric(names(num_chunks_of_each_listed_N))
              index_of_the_listed_N <-  if (any(listed_N >= N_of_the_case))
                                              which(listed_N == min(listed_N[listed_N >= N_of_the_case])) else
                                              which.max(listed_N)
              num_chunks <-  num_chunks_of_each_listed_N[[index_of_the_listed_N]]
              num_chunks <-  num_chunks[num_chunks >= threads_per_chain]
              num_chunks <-  pmax(fewest_num_chunks_of_grid, num_chunks)
              num_chunks <-  sort(unique(num_chunks))
              return(num_chunks[num_chunks <= N_of_the_case])

        }
        ##
        ## ---- When the largest N_chunks of a line (sampling or burn-in) is doubled again -------------------------------------------
        ##
        ## (whilst it is within 10% of the fastest of its line; only when it is the fastest of its line when the
        ##  environment has E5_DEBUG_DOUBLE_PAST_THE_LARGEST_ONLY_WHEN_IT_IS_THE_FASTEST = TRUE or 1, for timings at the
        ##  N_chunks of the equation only, whose lines are a few counts around its N_chunks)
        double_past_the_largest_only_when_it_is_the_fastest <-
              Sys.getenv("E5_DEBUG_DOUBLE_PAST_THE_LARGEST_ONLY_WHEN_IT_IS_THE_FASTEST", "FALSE") %in%
              c("1", "TRUE", "true", "T")
        fn_the_largest_is_doubled_again <-  function(TP_iter_of_the_line) {

              TP_iter_of_the_largest <-  TP_iter_of_the_line[length(TP_iter_of_the_line)]
              if (double_past_the_largest_only_when_it_is_the_fastest) {
                    return(TP_iter_of_the_largest >= max(TP_iter_of_the_line))
              }
              ## (the doublings end only once the two largest counts are BOTH at least 10% slower than the fastest of the
              ##  line, the peak; one count 10% slower is followed by the next one. It was: the largest alone)
              n_of_the_line <-  length(TP_iter_of_the_line)
              if (n_of_the_line < 2) return(TRUE)
              return(!all(TP_iter_of_the_line[c(n_of_the_line - 1, n_of_the_line)] <= max(TP_iter_of_the_line) / 1.1))

        }
        ## (the chunk search, with the option NicoStan.chunk_search_from_the_equations = TRUE: X = the equations'
        ##  N_chunks; X/2, X and 2X are timed; X the fastest ends it; X/2 or 2X the fastest goes on in that ONE direction,
        ##  one count at a time, and ends once it is slower twice in a row (two counts past the fastest); the fastest
        ##  timed is taken; every count within [max(1, N_threads/chain), min(N, most_num_chunks_of_grid)])
        chunk_search_from_the_equations <-  isTRUE(getOption("NicoStan.chunk_search_from_the_equations"))
        ## (no fixed cap on N_chunks: only the runner's own most_num_chunks_of_grid, Inf unless given, and N; it was
        ##  min(32768, ...))
        # most_num_chunks_of_the_chunk_search <-  min(32768, if (missing(most_num_chunks_of_grid)) Inf else most_num_chunks_of_grid)
        most_num_chunks_of_the_chunk_search <-  if (missing(most_num_chunks_of_grid)) Inf else most_num_chunks_of_grid
        ##
        ## ---- The chunk search: the grid with its next N_chunks, from the counts timed so far ------------------------------
        ##
        ## (the grid of the four chunk searches here, sampling and burn-in, each with a full call or a saved row, with
        ##  its next N_chunks from the one chunk search of NicoStan, BayesMVP and their runners,
        ##  fn_next_num_chunks_of_the_chunk_search(); a layout left out for memory has no TP_iter, so the timed counts
        ##  are the last length(TP_iter_of_grid) of the grid; a search here lasts at most 120 seconds)
        fn_num_chunks_of_grid_with_the_next_count_of_the_chunk_search <-  function(num_chunks_of_grid,
                                                                                   index_of_num_chunks,
                                                                                   TP_iter_of_grid,
                                                                                   first_counts_of_the_chunk_search,
                                                                                   all_rows,
                                                                                   N,
                                                                                   threads_per_chain) {

              counts_timed <-  num_chunks_of_grid[(index_of_num_chunks - length(TP_iter_of_grid) + 1):index_of_num_chunks]
              ## (the one chunk search; TP_iter is per second, so the seconds compared are 1 / TP_iter)
              next_count <-  fn_next_num_chunks_of_the_chunk_search(
                                   num_chunks_timed                  = counts_timed,
                                   seconds_of_each_num_chunks_timed  = 1 / TP_iter_of_grid,
                                   first_num_chunks                  = first_counts_of_the_chunk_search,
                                   fewest_num_chunks                 = max(1, threads_per_chain),
                                   most_num_chunks                   = min(N, most_num_chunks_of_the_chunk_search))
              ## (a chunk search lasts at most 20 seconds: the wall seconds of its layouts' own rows, no count after that)
              ## (a count that failed has TP_iter 0 and no row: only the counts with a row are taken from all_rows)
              seconds_of_this_chunk_search <-  sum(unlist(lapply(X    = utils::tail(all_rows, sum(TP_iter_of_grid > 0)),
                                                                 FUN  = function(row) row$wall_seconds_of_layout[1])),
                                                   na.rm = TRUE)
              ## (a chunk search lasts at most 40 seconds, set by hand: the wall seconds of its layouts' own rows, no count after
              ##  that; it was 20)
              # if (seconds_of_this_chunk_search > 20) next_count <-  NA
              ## (5 minutes, set by hand; it was 120 s)
              # if (seconds_of_this_chunk_search > 120) next_count <-  NA
              if (seconds_of_this_chunk_search > 300) next_count <-  NA
              ## (a count that failed has TP_iter 0 and adds 0 s above, and with nothing timed no count is ever 10% slower
              ##  than the fastest: once the first counts (X/2, X and 2X) have all failed, the search ends)
              if (length(TP_iter_of_grid) >= length(first_counts_of_the_chunk_search) && !any(TP_iter_of_grid > 0)) {
                    next_count <-  NA
              }
              if (!is.na(next_count)) num_chunks_of_grid <-  c(num_chunks_of_grid, next_count)
              return(num_chunks_of_grid)

        }
        ##
        ## ---- The layouts of the grids ----------------------------------------------------------------------------------------------
        ##
        if (!all(n_chains_sampling <= n_CPUs)) stop("n_chains_sampling <= n_CPUs is not TRUE")
        if (!all(phases_to_time %in% c("sampling", "burnin"))) stop("all(phases_to_time %in% c(\"sampling\", \"burnin\")) is not TRUE")
        threads_per_chain_of_sampling_layouts <-  c()
        if ("sampling" %in% phases_to_time) {
              threads_per_chain_of_sampling_layouts <-  threads_per_chain_of_sampling_grid[
                    threads_per_chain_of_sampling_grid * n_chains_sampling <= n_CPUs]
        }
        threads_per_chain_of_burnin_layouts <-  c()
        if ("burnin" %in% phases_to_time) {
              threads_per_chain_of_burnin_layouts <-  threads_per_chain_of_burnin_grid[
                    threads_per_chain_of_burnin_grid * n_chains_burnin <= n_CPUs]
        }
        ##
        ## ---- Every layout of the grids, before the doublings, and whether a full call of it is saved -------------------------------
        ##
        planned_layouts <-  list()
        for (math_backend in names(arguments_of_build_of_each_math_backend)) {
              for (N_name in names(Stan_data_list_of_each_N)) {
                    for (phase in phases_to_time) {
                          n_chains_of_the_phase <-  if (phase == "sampling") n_chains_sampling else
                                                          n_chains_burnin
                          threads_per_chain_of_the_phase <-  if (phase == "sampling")
                                                                   threads_per_chain_of_sampling_layouts else
                                                                   threads_per_chain_of_burnin_layouts
                          for (threads_per_chain in threads_per_chain_of_the_phase) {
                                num_chunks <-  fn_num_chunks_of_grid(threads_per_chain,
                                                                     as.numeric(N_name))
                                if (length(num_chunks) == 0) next
                                planned_layouts[[length(planned_layouts) + 1]] <-  data.frame(
                                      math_backend   = math_backend,
                                      N              = as.numeric(N_name),
                                      phase          = phase,
                                      n_chains       = n_chains_of_the_phase,
                                      n_threads_WCP  = threads_per_chain,
                                      num_chunks     = num_chunks,
                                      stringsAsFactors = FALSE)
                          }
                    }
              }
        }
        planned_layouts <-  if (length(planned_layouts) == 0) data.frame() else do.call(rbind, planned_layouts)
        if (nrow(planned_layouts) > 0) planned_layouts$already_saved <-  FALSE
        columns_of_a_layout <-  c("math_backend", "N", "phase", "n_chains", "n_threads_WCP", "num_chunks")
        if ((nrow(planned_layouts) > 0) && file.exists(output_file)) {
              rows_saved_before <-  utils::read.csv(output_file, stringsAsFactors = FALSE)
              if (!("timed_with_the_short_call_only" %in% names(rows_saved_before))) {
                    rows_saved_before$timed_with_the_short_call_only <-  FALSE
              }
              is_a_full_call <-  !(rows_saved_before$timed_with_the_short_call_only %in% TRUE)
              rows_saved_before <-  rows_saved_before[is_a_full_call, , drop = FALSE]
              if (all(columns_of_a_layout %in% names(rows_saved_before))) {
                    planned_layouts$already_saved <-  do.call(paste, planned_layouts[columns_of_a_layout]) %in%
                                                      do.call(paste, rows_saved_before[columns_of_a_layout])
              }
        }
        n_cases <-  length(arguments_of_build_of_each_math_backend) * length(Stan_data_list_of_each_N)
        n_layouts_to_time <-  if (nrow(planned_layouts) == 0) 0 else sum(!planned_layouts$already_saved)
        ## (a target call duration does not measure setup, calibration, retries or further chunk doublings)
        predicted_seconds_of_everything <-  NA_real_
        message(paste0("\033[36mTotal runtime estimate unavailable: complete measured wall durations of ",
                       "case setup and the remaining adaptive search are not available. ",
                       n_cases, " cases of math backend and N; ", nrow(planned_layouts),
                       " layouts before the doublings, ", n_layouts_to_time, " of them not saved yet; phases: ",
                       paste(phases_to_time, collapse = " and "), ".\033[0m"))
        if (isTRUE(dry_run)) {
              return(list(predicted_minutes_of_everything = predicted_seconds_of_everything / 60,
                          n_cases = n_cases,
                          most_layouts_of_each_case = if (n_cases == 0) 0 else nrow(planned_layouts) / n_cases,
                          threads_per_chain_of_burnin_grid = threads_per_chain_of_burnin_layouts,
                          n_chains_sampling = n_chains_sampling,
                          planned_layouts = planned_layouts))
        }
        ##
        fn_snapshot_or_NA <-  function() {

              if (is.null(fn_snapshot_hardware_counters)) return(NA_real_)
              return(fn_snapshot_hardware_counters())
        }

        fn_write_rows <-  function(rows) {

              rows$wall_seconds_of_layout <-  proc.time()[["elapsed"]] - wall_start_of_the_layout
              rows$wall_seconds_of_search_so_far <-  proc.time()[["elapsed"]] - wall_start_of_the_search
              rows$timing_library_md5 <-  unname(tools::md5sum(init_object$model_so_file))
              rows$saved_at <-  format(Sys.time(), "%Y-%m-%d %H:%M:%S")
              rows_of_this_layout <-  rows
              if (file.exists(output_file)) {
                    rows_saved <-  utils::read.csv(output_file, stringsAsFactors = FALSE)
                    for (column in setdiff(names(rows), names(rows_saved))) {
                          rows_saved[[column]] <-  rep(NA, nrow(rows_saved))
                    }
                    for (column in setdiff(names(rows_saved), names(rows))) rows[[column]] <-  NA
                    rows <-  rbind(rows_saved, rows[, names(rows_saved)])
              }
              ## (ONLY seconds per LEAPFROG STEP are ever written, for every row of the file, saved before or new,
              ##  sampling and burn-in alike: a row's seconds_per_leapfrog_step is its timed call over its iterations
              ##  times its own L; seconds_per_iteration, seconds_per_draw_over_all_chains and TP_iter are put in that
              ##  same unit; every other seconds column is blanked, so nothing at another L or another number of
              ##  iterations is ever saved; a row with no per-step seconds, e.g. a layout NOT TIMED, keeps no seconds)
              if (!("seconds_per_leapfrog_step" %in% names(rows))) rows$seconds_per_leapfrog_step <-  NA_real_
              if (!("time_unit" %in% names(rows))) rows$time_unit <-  NA_character_
              for (column in setdiff(c("seconds_per_iteration", "seconds_per_draw_over_all_chains", "TP_iter"), names(rows))) {
                    rows[[column]] <-  NA_real_
              }
              had_seconds_per_iteration <-  !is.na(rows$seconds_per_iteration)
              # not_per_step_yet <-  is.na(rows$time_unit) | rows$time_unit != "seconds per leapfrog step"
              not_per_step_yet <-  is.na(rows$seconds_per_leapfrog_step)
              if (any(not_per_step_yet)) {
                    raw_of_a_step <-  c("seconds_of_the_timed_call", "n_iterations_of_long_call", "L_of_the_timed_call")
                    step <-  rep(NA_real_, nrow(rows))
                    if (all(raw_of_a_step %in% names(rows))) {
                          step <-  rows$seconds_of_the_timed_call / (rows$n_iterations_of_long_call * rows$L_of_the_timed_call)
                    }
                    rows$seconds_per_leapfrog_step[not_per_step_yet] <-  step[not_per_step_yet]
              }
              ## (a row that had seconds but cannot give seconds_per_leapfrog_step, e.g. a row saved before the timed
              ##  call's seconds were kept: the file is never rewritten, so no saved row is lost and nothing that is not
              ##  per leapfrog step is written; the run stops and is run again under a new label)
              if (any(had_seconds_per_iteration & is.na(rows$seconds_per_leapfrog_step))) {
                    stop(paste0("E5_DEBUG: ", output_file, " holds rows with no seconds_per_leapfrog_step (no timed call, ",
                                "iterations and L saved); it is never rewritten: run again under a new label."))
              }
              # columns_of_seconds_kept <-  c("seconds_per_leapfrog_step", "seconds_per_iteration", "seconds_per_draw_over_all_chains",
              #                               "seconds_cap", "seconds_per_lp_grad_call", "seconds_of_the_timed_call",
              #                               "user_CPU_seconds_of_long_call", "kernel_CPU_seconds_of_long_call")
              # for (column in setdiff(grep("seconds", names(rows), value = TRUE), columns_of_seconds_kept)) rows[[column]] <-  NA_real_
              ## (the only time column ever written to the CSV is seconds_per_leapfrog_step = time / (L * n_iter);
              ##  every other time, seconds and TP_iter column is dropped while hardware counter columns stay intact)
              columns_of_time_to_drop <-  setdiff(grep("(^TP_iter$|^sampling_timing_attempts_URL_encoded_JSON$|seconds|time_unit)",
                                                       names(rows), value = TRUE, ignore.case = TRUE),
                                                  "seconds_per_leapfrog_step")
              if (length(columns_of_time_to_drop) > 0) {
                    rows <-  rows[, setdiff(names(rows), columns_of_time_to_drop), drop = FALSE]
              }
              utils::write.csv(rows, output_file, row.names = FALSE)
              return(value_not_printed <- rows_of_this_layout)

        }

        ##  a full call - same N, math backend, phase, N_chains, N_threads/chain and N_chunks - and saved in
        ##  output_file is read back and never timed again, so that a search stopped part way goes on where it
        ##  stopped, along the same path; each search of a phase that runs to its end, for an N and math backend,
        ##  is written to the file of finished searches beside output_file, which the runner reads to skip it)
        # file_of_finished_searches <-  sub("\\.csv$", "_finished_N_and_math_backend.csv", output_file)
        ## (a name longer than the 255 characters a file system allows, e.g. that of the tensor-product HSGP's
        ##  finished searches beside it; the shorter names stay where they were, so that nothing is timed again)
        file_of_finished_searches <-  sub("\\.csv$", "_finished_N_and_math_backend.csv", output_file)
        if (nchar(basename(file_of_finished_searches)) > 255) {
              folder_of_the_finished_searches <-  file.path(dirname(output_file),
                                                            "finished_N_and_math_backend_of_each_rows_file")
              dir.create(folder_of_the_finished_searches, showWarnings = FALSE)
              file_of_finished_searches <-  file.path(folder_of_the_finished_searches, basename(output_file))
        }
        fn_rows_saved_by_full_calls_of_the_case <-  function(N,
                                                             math_backend) {

              if (!file.exists(output_file)) return(NULL)
              rows_saved <-  utils::read.csv(output_file, stringsAsFactors = FALSE)
              if (!("timed_with_the_short_call_only" %in% names(rows_saved))) {
                    rows_saved$timed_with_the_short_call_only <-  FALSE
              }
              rows_saved <-  rows_saved[(rows_saved$N %in% N) &
                                        (rows_saved$math_backend %in% math_backend) &
                                        !(rows_saved$timed_with_the_short_call_only %in% TRUE), ]
              if (nrow(rows_saved) == 0) return(NULL)
              return(rows_saved)
        }

        fn_saved_rows_of_layouts <-  function(rows_saved_of_the_case,
                                              phase,
                                              n_chains,
                                              n_threads_WCP,
                                              num_chunks) {

              if (is.null(rows_saved_of_the_case)) return(NULL)
              is_layout <-  (rows_saved_of_the_case$phase %in% phase) &
                            (rows_saved_of_the_case$n_chains %in% n_chains) &
                            (rows_saved_of_the_case$n_threads_WCP %in% n_threads_WCP)
              if (!is.null(num_chunks)) {
                    is_layout <-  is_layout & (rows_saved_of_the_case$num_chunks %in% num_chunks)
              }
              rows <-  rows_saved_of_the_case[is_layout, ]
              if (nrow(rows) == 0) return(NULL)
              return(rows)
        }

        fn_search_is_finished <-  function(N,
                                           math_backend,
                                           phase,
                                           n_chains_of_the_search) {

              if (!file.exists(file_of_finished_searches)) return(FALSE)
              finished <-  utils::read.csv(file_of_finished_searches, stringsAsFactors = FALSE)
              ## (n_chains_of_the_search NA: a sampling search inferred from the rows saved before the file of
              ##  finished searches existed, whatever its number of chains)
              is_this_search <-  (finished$N == N) & (finished$math_backend == math_backend) &
                                 (finished$phase == phase) &
                                 (is.na(finished$n_chains_of_the_search) |
                                  (finished$n_chains_of_the_search == n_chains_of_the_search))
              ## (a search marked finished on another grid of N_chunks, e.g. the earlier one down to 50
              ##  observations per chunk, is searched again: its saved rows are used, and only the layouts it lacks
              ##  are timed)
              if (!("grid_of_num_chunks" %in% names(finished))) return(FALSE)
              is_this_search <-  is_this_search &
                                 (finished$grid_of_num_chunks %in% "E1_E2_chunk_counts_rounded_to_powers_of_2")
              return(any(is_this_search, na.rm = TRUE))
        }

        fn_write_finished_search <-  function(N,
                                              math_backend,
                                              phase,
                                              n_chains_of_the_search) {

              ## (a search with no row of its N, math backend and phase saved was not timed: it is not marked
              ##  finished, and is searched again on the next run)
              rows_saved <-  if (file.exists(output_file)) {
                    utils::read.csv(output_file, stringsAsFactors = FALSE)
              } else {
                    NULL
              }
              is_a_row_of_the_search <-  (rows_saved$N %in% N) & (rows_saved$math_backend %in% math_backend)
              if ("phase" %in% names(rows_saved)) {
                    is_a_row_of_the_search <-  is_a_row_of_the_search & (rows_saved$phase %in% phase)
              }
              if (!any(is_a_row_of_the_search)) {
                    message(paste0("\033[31m", math_backend, ", N = ", N, ", ", phase, " with ",
                                   n_chains_of_the_search, " chains: no row saved, ",
                                   "the search is not marked finished\033[0m"))
                    return(value_not_printed <- FALSE)
              }
              finished <-  data.frame(N                               = N,
                                      math_backend                    = math_backend,
                                      phase                           = phase,
                                      n_chains_of_the_search          = n_chains_of_the_search,
                                      how_it_is_known_to_be_finished  = "searched_to_the_end",
                                      grid_of_num_chunks              = "E1_E2_chunk_counts_rounded_to_powers_of_2",
                                      saved_at                        = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
                                      stringsAsFactors                = FALSE)
              if (file.exists(file_of_finished_searches)) {
                    finished_before <-  utils::read.csv(file_of_finished_searches, stringsAsFactors = FALSE)
                    if (!("grid_of_num_chunks" %in% names(finished_before))) {
                          finished_before$grid_of_num_chunks <-  NA_character_
                    }
                    finished <-  rbind(finished_before,
                                       finished)
              }
              utils::write.csv(finished, file_of_finished_searches, row.names = FALSE)
              message(paste0("\033[32m", math_backend, ", N = ", N, ", ", phase, " with ", n_chains_of_the_search,
                             " chains: search finished, written to ", basename(file_of_finished_searches),
                             "\033[0m"))
        }

        ##
        ## ---- the unbracketed lines:
        ##
        fn_write_unbracketed_line <-  function(N,
                                               math_backend,
                                               phase,
                                               n_chains_of_the_line,
                                               threads_per_chain_of_the_line,
                                               largest_num_chunks) {

              line <-  data.frame(rows_file           = basename(output_file),
                                  N                   = N,
                                  math_backend        = math_backend,
                                  phase               = phase,
                                  n_chains            = n_chains_of_the_line,
                                  n_threads_WCP       = threads_per_chain_of_the_line,
                                  largest_num_chunks  = largest_num_chunks,
                                  saved_at            = format(Sys.time(), "%Y-%m-%d %H:%M:%S"),
                                  stringsAsFactors    = FALSE)
              file_of_unbracketed_lines <-  file.path(dirname(output_file), "unbracketed_lines.csv")
              if (file.exists(file_of_unbracketed_lines)) {
                    line <-  rbind(utils::read.csv(file_of_unbracketed_lines, stringsAsFactors = FALSE),
                                   line)
              }
              utils::write.csv(line, file_of_unbracketed_lines, row.names = FALSE)
              message(paste0("\033[31m", math_backend, ", N = ", N, ", ", phase, " ", n_chains_of_the_line,
                             " x ", threads_per_chain_of_the_line, ": peak not bracketed at ", largest_num_chunks,
                             " chunks; line not complete\033[0m"))

        }

        ## (the fastest burn-in seconds per iteration of the full calls saved by this R process for an N and math
        ##  backend: the calls of the other chain counts, made before this one in the same process, are in the
        ##  output file; rows saved before this process started are left out)
        time_this_R_process_started <-  Sys.time() - proc.time()[["elapsed"]] - 1
        fn_fastest_seconds_per_iteration_of_burnin_saved_by_this_process <-  function(N,
                                                                                      math_backend) {

              if (!file.exists(output_file)) return(Inf)
              rows_saved <-  utils::read.csv(output_file, stringsAsFactors = FALSE)
              if (!all(c("phase", "saved_at") %in% names(rows_saved))) return(Inf)
              if (!("timed_with_the_short_call_only" %in% names(rows_saved))) {
                    rows_saved$timed_with_the_short_call_only <-  FALSE
              }
              rows <-  rows_saved[(rows_saved$phase %in% "burnin") &
                                  (rows_saved$N %in% N) &
                                  (rows_saved$math_backend %in% math_backend) &
                                  !(rows_saved$timed_with_the_short_call_only %in% TRUE) &
                                  (as.POSIXct(rows_saved$saved_at) >= time_this_R_process_started), ]
              if (nrow(rows) == 0) return(Inf)
              # return(min(rows$seconds_per_iteration, na.rm = TRUE))
              if ("seconds_per_leapfrog_step" %in% names(rows)) {
                    L_col <-  if ("L" %in% names(rows)) rows$L else 1
                    return(min(rows$seconds_per_leapfrog_step * L_col, na.rm = TRUE))
              }
              return(Inf)
        }

        seconds_of_short_call <-  seconds_of_the_short_call_that_screens_each_layout
        screening_is_on <-  isTRUE(seconds_of_short_call > 0)
        most_ratio_to_the_fastest_for_the_full_call <-  1 +
              fraction_slower_than_the_fastest_so_far_above_which_a_layout_keeps_its_short_call_only
        ##
        ## (the ground truth: every full timed call lasts between fewest_seconds_of_each_ground_truth_timed_call
        ##  and most_seconds_of_each_ground_truth_timed_call; its iterations and L come from the layout's own
        ##  short call, aiming at the middle; a full call outside them is a hard error that stops everything)
        if (!all(mode_of_the_timings %in% c("ground_truth", "not_ground_truth"))) stop("mode_of_the_timings %in% c(\"ground_truth\", \"not_ground_truth\") is not TRUE")
        is_the_ground_truth <-  identical(mode_of_the_timings, "ground_truth")
        seconds_aimed_at_by_each_ground_truth_timed_call <-  (fewest_seconds_of_each_ground_truth_timed_call +
                                                              most_seconds_of_each_ground_truth_timed_call) / 2
        ##  is sized from the measured speed of the layout timed before it, aiming at the middle of the window)
        # if (is_the_ground_truth && !screening_is_on) {
        #       stop(paste0("The ground truth needs seconds_of_the_short_call_that_screens_each_layout > 0: each ",
        #                   "layout's own short call sizes its full timed call."))
        # }
        ## (the seconds aimed at by the timed call after a layout whose saved row is used, as after a timed
        ##  layout)
        seconds_aimed_at_by_the_call_after_a_saved_layout <-  target_seconds_of_timed_call
        if (is_the_ground_truth) {
              seconds_aimed_at_by_the_call_after_a_saved_layout <-
                    seconds_aimed_at_by_each_ground_truth_timed_call
        }
        fn_N_iter_and_L_of_a_ground_truth_timed_call <-  function(seconds_per_iteration_at_L,
                                                                  L,
                                                                  what) {

              ## (a short call too quick for the chains' timer gives 0 s per iteration (the laptop, Weibull at
              ##  N = 337, burn-in 4 x 4 / 8: "1 timed iterations in 0 s", which stopped the burn-in ground truth
              ##  with "missing value where TRUE/FALSE needed"): such a call is sized from 0.001 s per iteration,
              ##  the smallest time the timer tells apart, and a call outside its limits is then sized again from
              ##  its own seconds per iteration, as every other call)
              if (!is.finite(seconds_per_iteration_at_L) || seconds_per_iteration_at_L <= 0) {
                    message(paste0("\033[33m", what, ": the short call gave ", seconds_per_iteration_at_L,
                                   " s per iteration (too quick for the timer): sized from 0.001 s per ",
                                   "iteration instead\033[0m"))
                    seconds_per_iteration_at_L <-  0.001
              }
              seconds_per_leapfrog_step <-  seconds_per_iteration_at_L / L
              # if (!isTRUE(seconds_per_leapfrog_step <= most_seconds_of_each_ground_truth_timed_call)) {
              ## (a call of one leapfrog step cannot be made shorter: it may last up to
              ##  most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step, above the upper limit of the
              ##  other calls)
              if (minimum_L == 1L && !isTRUE(seconds_per_leapfrog_step <=
                          most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step)) {
                    stop(paste0(what, ": one leapfrog step of every chain lasts ",
                                formatC( seconds_per_leapfrog_step,
                                         format = "f",
                                         digits = 2), " s, more than the ",
                                most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step,
                                " s that a ground-truth timed call of one leapfrog step may last."))
              }
              ##  lowered only when one iteration at L_preferred lasts longer than the most seconds allowed, so a
              ##  call at a lowered L with more than 1 iteration breaks it: the iterations and L are worked out
              ##  from the seconds of one leapfrog step, never kept at the lowered L of the call before. 18 Oct
              ##  2026: 63 rows at N >= 100,000 had L below 10 with 2 or more iterations, e.g. 2 iterations at
              ##  L = 2 for 180 x 1 / 1024 of JLS on Stan math at N = 200,000)
              seconds_per_iteration_at_L <-  seconds_per_leapfrog_step * L_preferred
              L <-  L_preferred
              if (seconds_per_iteration_at_L <= most_seconds_of_each_ground_truth_timed_call) {
                    N_iter <-  max(1, round(seconds_aimed_at_by_each_ground_truth_timed_call /
                                            seconds_per_iteration_at_L))
                    ## (a whole number of iterations at L can miss the limits, e.g. 0.8 s per iteration with
                    ##  limits of 1 and 1.5 s: 1 iteration is too short and 2 too long; then the fewest
                    ##  iterations that reach the fewest seconds, at the L that brings the call to the aim)
                    if (N_iter * seconds_per_iteration_at_L < fewest_seconds_of_each_ground_truth_timed_call) {
                          N_iter <-  ceiling(fewest_seconds_of_each_ground_truth_timed_call /
                                             seconds_per_iteration_at_L)
                    }
                    ##  would last longer than the most seconds allowed)
                    # while (N_iter > 1 &&
                    #        N_iter * seconds_per_iteration_at_L > most_seconds_of_each_ground_truth_timed_call) {
                    #       N_iter <-  N_iter - 1
                    # }
                    ## (the upper limit takes priority when whole iteration counts miss the timing band)
                    # while (N_iter > 1 &&
                    #        N_iter * seconds_per_iteration_at_L > most_seconds_of_each_ground_truth_timed_call) {
                    #       N_iter <-  N_iter - 1
                    # }
                    ## (never below the fewest seconds: when one iteration fewer would be too short, e.g. 0.7 s
                    ##  per iteration with limits of 0.75 and 1.25 s, the call keeps its 2 iterations, 1.4 s)
                    while (N_iter > 1 &&
                           N_iter * seconds_per_iteration_at_L > most_seconds_of_each_ground_truth_timed_call &&
                           (N_iter - 1) * seconds_per_iteration_at_L >=
                           fewest_seconds_of_each_ground_truth_timed_call) {
                          N_iter <-  N_iter - 1
                    }
                    # if (N_iter * seconds_per_iteration_at_L > most_seconds_of_each_ground_truth_timed_call) {
                    #       L_of_the_call <-  max(1, min(L, round(seconds_aimed_at_by_each_ground_truth_timed_call /
                    #                                             (N_iter * seconds_per_leapfrog_step))))
                    #       return(list(N_iter = N_iter, L = L_of_the_call))
                    # }
                    return(list(N_iter = N_iter, L = L))
              }
              L_of_the_call <-  max(minimum_L, min(L, round(seconds_aimed_at_by_each_ground_truth_timed_call /
                                                    seconds_per_leapfrog_step)))
              # while (L_of_the_call > 1L &&
              #        L_of_the_call * seconds_per_leapfrog_step > most_seconds_of_each_ground_truth_timed_call) {
              #
              #       L_of_the_call <-  L_of_the_call - 1L
              #
              # }
              ## (never below the fewest seconds: when one leapfrog step fewer would be too short, e.g. 0.7 s per
              ##  step with limits of 0.75 and 1.25 s, the call keeps its 2 steps, 1.4 s)
              if (L_of_the_call * seconds_per_leapfrog_step < fewest_seconds_of_each_ground_truth_timed_call) {
                    L_of_the_call <-  min(L, ceiling(fewest_seconds_of_each_ground_truth_timed_call /
                                                     seconds_per_leapfrog_step))
              }
              while (L_of_the_call > minimum_L &&
                     L_of_the_call * seconds_per_leapfrog_step > most_seconds_of_each_ground_truth_timed_call &&
                     (L_of_the_call - 1L) * seconds_per_leapfrog_step >=
                     fewest_seconds_of_each_ground_truth_timed_call) {

                    L_of_the_call <-  L_of_the_call - 1L

              }
              return(list(N_iter = 1, L = L_of_the_call))
        }

        ## (the ground truth: a timed call outside its limits is sized again from its own seconds per iteration -
        ##  N_iter first, then L once N_iter is 1, from the L of the lp_grad rule - and timed again, at most 6
        ##  times, then one iteration at L = 1; NULL when the call is kept or cannot be sized again)
        fn_N_iter_and_L_of_a_ground_truth_call_outside_its_limits <-  function(seconds_of_the_call,
                                                                              seconds_per_iteration_of_the_call,
                                                                              L_of_the_call,
                                                                              L_of_the_lp_grad_rule,
                                                                              n_times_sized_again,
                                                                              seconds_one_fewer,
                                                                              what) {

              if (!is_the_ground_truth) return(NULL)
              if (isTRUE(seconds_of_the_call >= fewest_seconds_of_each_ground_truth_timed_call &&
                         seconds_of_the_call <= most_seconds_of_each_ground_truth_timed_call)) return(NULL)
              if (!is.finite(seconds_of_the_call) || !is.finite(seconds_per_iteration_of_the_call)) {

                    stop(paste0(what, ": the timed duration must be finite."))

              }
              ## (a call of one leapfrog step - 1 iteration at L = 1 - cannot be made shorter: it is kept when it
              ##  lasts at most most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step)
              ## (the fewest leapfrog steps, minimum_L, in seconds_per_leapfrog_step's own call: one iteration)
              is_a_call_of_one_leapfrog_step <-  isTRUE(L_of_the_call <= minimum_L &&
                                                        abs(seconds_of_the_call -
                                                            seconds_per_iteration_of_the_call) <=
                                                        1e-9 * seconds_of_the_call)
              if (is_a_call_of_one_leapfrog_step &&
                  isTRUE(seconds_of_the_call > most_seconds_of_each_ground_truth_timed_call) &&
                  isTRUE(seconds_of_the_call <= most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step)) {
                    return(NULL)
              }
              ## (after repeated resizing, finish with the smallest call instead of alternating between sizes)
              if (n_times_sized_again >= 6) {

                    if (is_a_call_of_one_leapfrog_step || seconds_of_the_call <= 0 ||
                        seconds_per_iteration_of_the_call <= 0) return(NULL)
                    ## (one iteration at the fewest leapfrog steps; its row is seconds_per_leapfrog_step)
                    return(list(N_iter = 1L, L = minimum_L))

              }
              ## (keep the under-limit call when another whole iteration would exceed the upper limit)
              # if (isTRUE(seconds_of_the_call > 0 &&
              #            seconds_of_the_call <= most_seconds_of_each_ground_truth_timed_call &&
              #            seconds_of_the_call + seconds_per_iteration_of_the_call >=
              #            most_seconds_of_each_ground_truth_timed_call * (1 - 8 * .Machine$double.eps))) {
              #       return(NULL)
              # }
              ## (a call of 2 or more iterations whose one iteration fewer would last less than the fewest seconds
              ##  is the shortest call that reaches them: it may last longer than the most seconds)
              if (isTRUE(seconds_of_the_call > most_seconds_of_each_ground_truth_timed_call &&
                         round(seconds_of_the_call / seconds_per_iteration_of_the_call) >= 2 &&
                         seconds_of_the_call - seconds_per_iteration_of_the_call <
                         fewest_seconds_of_each_ground_truth_timed_call)) {
                    return(NULL)
              }
              ## (the same for 1 iteration at L of 2 or more, when one leapfrog step fewer would be too short)
              if (isTRUE(seconds_of_the_call > most_seconds_of_each_ground_truth_timed_call &&
                         round(seconds_of_the_call / seconds_per_iteration_of_the_call) == 1 &&
                         L_of_the_call >= 2 &&
                         seconds_of_the_call * (L_of_the_call - 1) / L_of_the_call <
                         fewest_seconds_of_each_ground_truth_timed_call)) {
                    return(NULL)
              }
              message(paste0("  ", what, ": ", formatC(seconds_of_the_call, format = "f", digits = 2),
                             " s, outside the limits: sized again from this call and timed again"))
              return(fn_N_iter_and_L_of_a_ground_truth_timed_call(
                           seconds_per_iteration_at_L  = seconds_per_iteration_of_the_call *
                                                         L_of_the_lp_grad_rule / L_of_the_call,
                           L                           = L_of_the_lp_grad_rule,
                           what                        = what))
        }

        # fn_stop_if_a_ground_truth_timed_call_lasted_too_long_or_too_short <-  function(seconds_of_the_call,
        #                                                                               what) {
        fn_stop_if_a_ground_truth_timed_call_lasted_too_long_or_too_short <-  function(seconds_of_the_call,
                                                                                      N_iter_of_the_call,
                                                                                      L_of_the_call,
                                                                                      seconds_one_fewer,
                                                                                      what) {

              message(paste0("  ", what, ": ", formatC(seconds_of_the_call, format = "f", digits = 2), " s"))
              if (!is_the_ground_truth) return(value_not_printed <- NULL)
              if (!isTRUE(is.finite(seconds_of_the_call) && seconds_of_the_call > 0)) {

                    stop(paste0(what, ": the timed duration must be positive and finite."))

              }
              ## (a call of one leapfrog step - 1 iteration at L = 1 - cannot be made shorter: it may last up to
              ##  most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step)
              most_seconds_of_this_call <-  most_seconds_of_each_ground_truth_timed_call
              ## (one iteration at the fewest leapfrog steps; its row is seconds_per_leapfrog_step)
              if (isTRUE(N_iter_of_the_call == 1 && L_of_the_call <= minimum_L)) {
                    most_seconds_of_this_call <-  most_seconds_of_a_ground_truth_timed_call_of_one_leapfrog_step
                    if (isTRUE(is.finite(seconds_of_the_call) && seconds_of_the_call > 0 &&
                               seconds_of_the_call <= most_seconds_of_this_call)) return(value_not_printed <- NULL)
              }
              ## (whole iteration counts may miss the lower bound, never the upper bound)
              # if (isTRUE(N_iter_of_the_call >= 1 && seconds_of_the_call > 0 &&
              #            seconds_of_the_call <= most_seconds_of_each_ground_truth_timed_call &&
              #            seconds_of_the_call * (N_iter_of_the_call + 1) / N_iter_of_the_call >=
              #            most_seconds_of_each_ground_truth_timed_call * (1 - 8 * .Machine$double.eps))) {
              #       return(invisible(NULL))
              # }
              ## (a call of 2 or more iterations whose one iteration fewer would last less than the fewest seconds
              ##  is the shortest call that reaches them: it may last longer than the most seconds)
              if (isTRUE(seconds_of_the_call > most_seconds_of_each_ground_truth_timed_call &&
                         N_iter_of_the_call >= 2 &&
                         seconds_of_the_call * (N_iter_of_the_call - 1) / N_iter_of_the_call <
                         fewest_seconds_of_each_ground_truth_timed_call)) {
                    return(value_not_printed <- NULL)
              }
              ## (the same for 1 iteration at L of 2 or more, when one leapfrog step fewer would be too short)
              if (isTRUE(seconds_of_the_call > most_seconds_of_each_ground_truth_timed_call &&
                         N_iter_of_the_call == 1 && L_of_the_call >= 2 &&
                         seconds_of_the_call * (L_of_the_call - 1) / L_of_the_call <
                         fewest_seconds_of_each_ground_truth_timed_call)) {
                    return(value_not_printed <- NULL)
              }
              if (!isTRUE(seconds_of_the_call >= fewest_seconds_of_each_ground_truth_timed_call) ||
                  # !isTRUE(seconds_of_the_call <= most_seconds_of_each_ground_truth_timed_call)) {
                  !isTRUE(seconds_of_the_call <= most_seconds_of_this_call)) {
                    stop(paste0(what, ": the ground-truth timed call lasted ",
                                formatC(seconds_of_the_call, format = "f", digits = 2), " s, outside ",
                                fewest_seconds_of_each_ground_truth_timed_call, " to ",
                                most_seconds_of_this_call, " s."))
              }
              return(value_not_printed <- NULL)
        }

        ##
        ## (the N_chunks of a grid: none, one chunk per thread, and the equations' N_chunks times each multiplier;
        ##  powers of two, at least one chunk per thread, without an upper chunk-count limit)
        ##  chunk or fewer, at every N and in every model; and then on, in the loops below, whilst the largest
        ##  N_chunks timed is within 10% of the fastest of its line, so that the fastest is never at the edge)
        # fn_num_chunks_of_grid <-  function(threads_per_chain, num_chunks_from_equations, most_num_chunks) {
        #       num_chunks <-  c(1, threads_per_chain,
        #                        num_chunks_from_equations * multipliers_of_equations_num_chunks)
        ## (the earlier grid, replaced by fn_num_chunks_of_grid() above: the equations' N_chunks times each
        ##  multiplier and the powers of two down to 50 observations per chunk)
        # fn_num_chunks_of_grid <-  function(threads_per_chain, num_chunks_from_equations, most_num_chunks,
        #                                    N_of_the_case) {
        #
        #       log2_of_one_chunk_per_thread <-  ceiling(log2(max(1, threads_per_chain)))
        #       # log2_of_50_observations_per_chunk <-  max(log2_of_one_chunk_per_thread,
        #       #                                           ceiling(log2(N_of_the_case / 50)))
        #       ##
        #       ## ---- The doublings go on to the first power of two whose chunk_size is 50 or fewer ---------------------------------
        #       ##
        #       log2_of_50_observations_per_chunk <-  log2_of_one_chunk_per_thread
        #       while ((2^log2_of_50_observations_per_chunk < N_of_the_case) &&
        #              (fn_chunk_size_and_number_of_blocks_from_N_and_N_chunks(
        #                     N         = N_of_the_case,
        #                     N_chunks  = 2^log2_of_50_observations_per_chunk)$chunk_size > 50)) {
        #
        #             log2_of_50_observations_per_chunk <-  log2_of_50_observations_per_chunk + 1
        #
        #       }
        #       num_chunks <-  c(1, threads_per_chain,
        #                        num_chunks_from_equations * multipliers_of_equations_num_chunks,
        #                        2^(log2_of_one_chunk_per_thread:log2_of_50_observations_per_chunk))
        #       num_chunks <-  2^round(log2(pmax(1, num_chunks)))
        #       # num_chunks <-  pmax(threads_per_chain, num_chunks)
        #       ## (at least the smallest power of two with one chunk per thread, e.g. 32 at 24 threads: TBB's
        #       ##  halving runs a power of two of chunks, so any other N_chunks runs more chunks than it says)
        #       num_chunks <-  pmax(2^log2_of_one_chunk_per_thread, num_chunks)
        #       if (threads_per_chain == 1) num_chunks <-  c(1, num_chunks)
        #       ## (no layout with fewer than fewest_num_chunks_of_grid chunks, e.g. none unchunked at a large N,
        #       ##  where those layouts are far too slow to time)
        #       num_chunks <-  pmax(fewest_num_chunks_of_grid, num_chunks)
        #       num_chunks <-  sort(unique(num_chunks))
        #       ## (the same chunk_size is the same model data: retain the smallest requested count once.)
        #       # return(num_chunks[!duplicated(ceiling(N_of_the_case / num_chunks))])
        #       ## (the N_chunks of the grid are powers of two, each with its own chunk_size and so its own chunks of
        #       ##  reduce_sum_static; more chunks than N cannot run)
        #       return(num_chunks[num_chunks <= N_of_the_case])
        # }

        ##
        all_rows <-  list()
        for (math_backend in names(arguments_of_build_of_each_math_backend)) {
          # for (N_name in names(Stan_data_list_of_each_N)) {
          ## (N going up, N1 first, so that the floor of each N comes from the smaller N: Enzo 9 Dec 2026 15:34)
          for (N_name in names(Stan_data_list_of_each_N)[order(as.numeric(names(Stan_data_list_of_each_N)))]) {

              arguments_of_build <-  arguments_of_build_of_each_math_backend[[math_backend]]
              Stan_data_list <-  Stan_data_list_of_each_N[[N_name]]
              N <-  as.numeric(N_name)
              # Stan_data_list$chunk_size <-  as.integer(N)
              ## (the data as one chunk: chunk_size and N_blocks of N_chunks = 1, from the one chunk_size formula)
              Stan_data_list <-  fn_Stan_data_list_with_the_chunks_of_N_chunks(Stan_data_list  = Stan_data_list,
                                                                               N               = N,
                                                                               N_chunks        = 1)
              ## (a library built with auto_chunking = TRUE: 1 chunk, no chunking, for its set-up, M_bytes/chain
              ##  and lp_grad timing, set before (2) below; the timer sets each layout's N_chunks)
              library_is_auto_chunked <-  isTRUE(arguments_of_build$auto_chunking)
              Stan_data_list_of_the_set_up <-  Stan_data_list
              most_num_chunks <-  Inf
              ## (the library as it was built: its nuisance blocks held by NicoStan when built with
              ##  nuisance_params)
              nuisance_params_and_file <-  fn_nuisance_params_and_file_of_the_library(
                                                 arguments_of_build = arguments_of_build)
              nuisance_params_of_the_library <-  nuisance_params_and_file$nuisance_params
              so_file <-  R_fn_library_of_Stan_model_file(model_file     =
                                                                nuisance_params_and_file$Stan_model_file_path,
                                                          auto_chunking  = library_is_auto_chunked)
              so_file_mtime_before <-  file.info(so_file)$mtime
              message(paste0("\033[36m", math_backend, ", N = ", N, " ...\033[0m"))
              ## (the searches of this N and math backend already finished are skipped, the whole case when every
              ##  phase of this call is finished: nothing is loaded or timed again)
              sampling_search_is_finished <-  ("sampling" %in% phases_to_time) &&
                                              fn_search_is_finished(N, math_backend, "sampling",
                                                                    n_chains_sampling)
              burnin_search_is_finished <-  ("burnin" %in% phases_to_time) &&
                                            fn_search_is_finished(N, math_backend, "burnin", n_chains_burnin)
              sampling_line_not_bracketed <-  FALSE
              burnin_line_not_bracketed <-  FALSE
              if (sampling_search_is_finished) {
                    message(paste0("\033[36m", math_backend, ", N = ", N, ": sampling search already finished ",
                                   "(", basename(file_of_finished_searches), "): not timed again\033[0m"))
              }
              if (burnin_search_is_finished) {
                    message(paste0("\033[36m", math_backend, ", N = ", N, ": burn-in search with ",
                                   n_chains_burnin, " chains already finished (",
                                   basename(file_of_finished_searches),
                                   "): not timed again\033[0m"))
              }
              if (!("sampling" %in% phases_to_time) || sampling_search_is_finished) {
                    if (!("burnin" %in% phases_to_time) || burnin_search_is_finished) next
              }
              rows_saved_of_the_case <-  fn_rows_saved_by_full_calls_of_the_case(N, math_backend)
              ##
              ## ---- (1) the library, initialised with the arguments of its build (never rebuilt):
              ##
              ## (a library in NicoStan's nuisance-block form: the size of its nuisance block, which NicoStan
              ##  samples; 0 for every other library)
              n_nuisance_owned_by_NicoStan <-  if (is.null(n_nuisance_owned_by_NicoStan_of_each_N)) 0 else
                                                     n_nuisance_owned_by_NicoStan_of_each_N[[N_name]]
              init_object <-  initialise_model( Model_type            = "Stan",
                                                sample_nuisance       = TRUE,
                                                Stan_data_list        = Stan_data_list_of_the_set_up,
                                                N                     = N,
                                                Stan_model_file_path  = arguments_of_build$Stan_model_file_path,
                                                Stan_cpp_user_header  = arguments_of_build$Stan_cpp_user_header,
                                                stanc_args            = arguments_of_build$stanc_args,
                                                make_args             = arguments_of_build$make_args,
                                                auto_chunking         = library_is_auto_chunked,
                                                compile               = TRUE,
                                                n_nuisance_override   = if (n_nuisance_owned_by_NicoStan > 0)
                                                                              n_nuisance_owned_by_NicoStan else
                                                                              NULL,
                                                nuisance_params       = nuisance_params_of_the_library,
                                                ## (a regular library: the nuisance blocks named by the user,
                                                names_of_the_nuisance_blocks_of_a_regular_library  =
                                                      if (n_nuisance_owned_by_NicoStan > 0 ||
                                                          !is.null(nuisance_params_of_the_library)) NULL else
                                                            names_of_the_nuisance_blocks_of_a_regular_library,
                                                stream = NULL,
                                                model_args_list = NULL,
                                                force_recompile = FALSE,
                                                cmdstanr_model_fit_obj = NULL,
                                                Stan_cpp_flags = NULL,
                                                Stan_model_math_functions = "Stan_math",
                                                BayesMVP_AVX_headers_folder = NULL)
              if (!identical(file.info(so_file)$mtime, so_file_mtime_before)) {
                    stop(paste0(math_backend, ": the library ", so_file, " was rebuilt by initialise_model(); ",
                                "build it beforehand with the same arguments."))
              }
              ##
              ## (a regular library with named nuisance blocks: the blocks must be its first unconstrained
              ##  coordinates; their size, from the library's own unconstrained names, is its n_nuisance, never
              ##  the size of whichever block happens to be declared first)
              names_of_nuisance_blocks <-  names_of_the_nuisance_blocks_of_a_regular_library
              if ((n_nuisance_owned_by_NicoStan == 0) && is.null(names_of_nuisance_blocks)) {
                    stop(paste0(math_backend, ", N = ", N, ": the nuisance blocks of the regular library ",
                                so_file, " are not named (names_of_the_nuisance_blocks_of_a_regular_library; ",
                                "character(0) for none): NicoStan never chooses them itself."))
              }
              if ((n_nuisance_owned_by_NicoStan == 0) && !is.null(names_of_nuisance_blocks)) {
                    unconstrained_names <-  init_object$bs_model$param_unc_names()
                    is_nuisance_coordinate <-  rep(FALSE, length(unconstrained_names))
                    ## (the parameters block of the model's Stan file: a named block with no values at this N,
                    ##  e.g. an array of the studies with 4 index tests when there are none, must still be
                    ##  declared there)
                    Stan_model_text <-  paste(readLines(arguments_of_build$Stan_model_file_path), collapse = "\n")
                    parameters_block_text <-  regmatches(Stan_model_text,
                                                         regexpr("(?s)\\nparameters\\s*\\{.*?\\n\\}",
                                                                 Stan_model_text, perl = TRUE))
                    for (name_of_block in names_of_nuisance_blocks) {
                          ## (an element of an array, vector or matrix is named "block.", an element of a tuple
                          ##  "block:" (a tuple of nuisance blocks, e.g. tuple(matrix[N, K], vector[N]) block))
                          is_coordinate_of_block <-  (unconstrained_names == name_of_block) |
                                                     substr(unconstrained_names, 1, nchar(paste0(name_of_block, "."))) == paste0(name_of_block, ".") |
                                                     substr(unconstrained_names, 1, nchar(paste0(name_of_block, ":"))) == paste0(name_of_block, ":")
                          is_declared <-  grepl(paste0("\\b", name_of_block, "\\s*;"), parameters_block_text,
                                                perl = TRUE)
                          if (!any(is_coordinate_of_block) && !isTRUE(is_declared)) {
                                stop(paste0(math_backend, ", N = ", N, ": the nuisance block ", name_of_block,
                                            " is not a parameter of the library ", so_file, "."))
                          }
                          is_nuisance_coordinate <-  is_nuisance_coordinate | is_coordinate_of_block
                    }
                    n_nuisance_named <-  sum(is_nuisance_coordinate)
                    if (!identical(which(is_nuisance_coordinate), seq_len(n_nuisance_named))) {
                          stop(paste0(math_backend, ", N = ", N, ": the nuisance blocks ",
                                      paste(names_of_nuisance_blocks, collapse = ", "),
                                      " are not the first unconstrained coordinates of the library ", so_file,
                                      "; a regular library cannot reorder them (NicoStan's nuisance-block form ",
                                      "can: nuisance_params of initialise_model())."))
                    }
                    if (n_nuisance_named != init_object$n_nuisance) {
                          init_object <-  initialise_model(
                                Model_type            = "Stan",
                                sample_nuisance       = TRUE,
                                Stan_data_list        = Stan_data_list_of_the_set_up,
                                N                     = N,
                                Stan_model_file_path  = arguments_of_build$Stan_model_file_path,
                                Stan_cpp_user_header  = arguments_of_build$Stan_cpp_user_header,
                                stanc_args            = arguments_of_build$stanc_args,
                                make_args             = arguments_of_build$make_args,
                                auto_chunking         = library_is_auto_chunked,
                                compile               = TRUE,
                                n_nuisance_override   = n_nuisance_named,
                                nuisance_params       = nuisance_params_of_the_library,
                                stream = NULL,
                                names_of_the_nuisance_blocks_of_a_regular_library = NULL,
                                model_args_list = NULL,
                                force_recompile = FALSE,
                                cmdstanr_model_fit_obj = NULL,
                                Stan_cpp_flags = NULL,
                                Stan_model_math_functions = "Stan_math",
                                BayesMVP_AVX_headers_folder = NULL)
                          if (!identical(file.info(so_file)$mtime, so_file_mtime_before)) {
                                stop(paste0(math_backend, ": the library ", so_file, " was rebuilt by ",
                                            "initialise_model(); build it beforehand with the same arguments."))
                          }
                    }
                    message(colourise(paste0(math_backend, ", N = ", N, ": nuisance blocks ",
                                             paste(names_of_nuisance_blocks, collapse = ", "), " = the first ",
                                             init_object$n_nuisance, " unconstrained coordinates; ",
                                             init_object$n_params_main, " main parameters"), "cyan",
                                      bg = NULL))
              }
              ##
              ## ---- The library that runs each layout: the cell's own library, or its stock library for a one-chunk
              ##      layout of an AUTO-CHUNKING library (initialised once per N and math backend, when its first
              ##      one-chunk layout is timed):
              ##
              cache_of_the_libraries <-  list2env(list())
              cache_of_the_libraries$init_object_of_the_stock_library <-  NULL
              cache_of_the_libraries$md5_of_each_library_that_ran_a_layout <-  list()
              fn_library_that_runs_the_layout <-  function(num_chunks) {

                    is_a_one_chunk_layout_of_auto_chunking <-  library_is_auto_chunked && (num_chunks == 1) &&
                          isTRUE(one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library)
                    why_the_stock_library_is_not_used <-  NA_character_
                    if (is_a_one_chunk_layout_of_auto_chunking) {
                          why_the_stock_library_is_not_used <-  fn_stock_library_of_the_auto_chunked_cell(
                                arguments_of_build = arguments_of_build)$why_it_is_not_used
                    }
                    runs_on_the_stock_library <-  is_a_one_chunk_layout_of_auto_chunking &&
                                                  is.na(why_the_stock_library_is_not_used)
                    if (runs_on_the_stock_library && is.null(cache_of_the_libraries$init_object_of_the_stock_library)) {
                          cache_of_the_libraries$init_object_of_the_stock_library <-
                                fn_init_object_of_the_stock_library_of_the_auto_chunked_cell(
                                      arguments_of_build             = arguments_of_build,
                                      Stan_data_list_of_the_set_up   = Stan_data_list_of_the_set_up,
                                      N                              = N,
                                      n_nuisance_owned_by_NicoStan   = n_nuisance_owned_by_NicoStan,
                                      init_object_of_the_cell        = init_object,
                                      math_backend                   = math_backend)
                    }
                    init_object_of_the_layout <-  if (runs_on_the_stock_library) cache_of_the_libraries$init_object_of_the_stock_library else
                                                        init_object
                    model_so_file_of_the_layout <-  normalizePath(init_object_of_the_layout$model_so_file)
                    if (is.null(cache_of_the_libraries$md5_of_each_library_that_ran_a_layout[[model_so_file_of_the_layout]])) {
                          cache_of_the_libraries$md5_of_each_library_that_ran_a_layout[[model_so_file_of_the_layout]] <-
                                unname(tools::md5sum(model_so_file_of_the_layout))
                    }
                    ## (library_of_the_one_chunk_layout, for a one-chunk layout of an AUTO-CHUNKING library: "stock";
                    ##  "auto_chunking" when one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library
                    ##  is FALSE; "auto_chunking_because_<why>" when the stock library is missing or older than its
                    ##  .stan file; NA for every other layout)
                    library_of_the_one_chunk_layout <-  NA_character_
                    if (library_is_auto_chunked && (num_chunks == 1)) {
                          library_of_the_one_chunk_layout <-  if (runs_on_the_stock_library) "stock" else
                                                              if (!is.na(why_the_stock_library_is_not_used))
                                                                    paste0("auto_chunking_because_",
                                                                           why_the_stock_library_is_not_used) else
                                                                    "auto_chunking"
                    }
                    return(list(init_object                      = init_object_of_the_layout,
                                runs_on_the_stock_library        = runs_on_the_stock_library,
                                library_of_the_one_chunk_layout  = library_of_the_one_chunk_layout,
                                library_that_ran_the_layout      = model_so_file_of_the_layout,
                                md5_of_the_library_that_ran_the_layout  =
                                      cache_of_the_libraries$md5_of_each_library_that_ran_a_layout[[model_so_file_of_the_layout]]))

              }
              ## (the columns of a row that say which library ran its layout)
              fn_rows_with_the_library_that_ran_the_layout <-  function(rows,
                                                                        library_of_the_layout) {

                    rows$library_of_the_one_chunk_layout <-  library_of_the_layout$library_of_the_one_chunk_layout
                    rows$md5_of_the_library_that_ran_the_layout <-
                          library_of_the_layout$md5_of_the_library_that_ran_the_layout
                    rows$library_that_ran_the_layout <-  library_of_the_layout$library_that_ran_the_layout
                    return(rows)

              }
              JSON_text <-  fn_JSON_text_of_Stan_data_list(Stan_data_list = Stan_data_list)
              JSON_text_of_the_set_up <-  if (library_is_auto_chunked) fn_JSON_text_of_Stan_data_list(
                                                Stan_data_list = Stan_data_list_of_the_set_up) else JSON_text
              ##
              ## ---- (2) M_bytes/chain, (3) L and N_iter from the seconds of one lp_grad call:
              ##
              ## (this N's M_bytes/chain is not measured yet: the bytes of one chunk are not set at this one chunk)
              init_object$M_bytes_per_chain_of_auto_chunking <-  NULL
              fn_set_the_chunks_of_auto_chunking_of_the_library(init_object  = init_object,
                                                                N            = N,
                                                                N_chunks     = 1)
              ## (the set-up is done once for each library and N, then kept and used again by every later pass: its
              ##  M_bytes/chain and its lp_grad timing, and the chunk counts its first pass timed, sit in one file of the
              ##  working folder under the library's md5 and N; a later pass of the same library and N reads them, with
              ##  no fresh-process M child, no lp_grad timing and no chunk search, and times the same counts, so that
              ##  every count has one row a pass to average. A rebuilt library (a new md5) or a new N sets up again.)
              key_of_the_setup <-  paste0(unname(tools::md5sum(init_object$model_so_file)), "_N_", N)
              ## (one store file for each library and N: the one store of every library and N had grown to 241 MB, and
              ##  the first pass read and wrote all of it again at every chunk count, about 27 s a count against about
              ##  1 s of timed sampling. Nothing timed changes: the same set-up is kept and read again, from a file of
              ##  this library and N only. A library and N whose set-up sits only in the old store reads it from there,
              ##  once, so passes already started go on as they were.)
              file_of_the_setup_store <-  file.path(getwd(), paste0("store_of_the_set_up_of_E5_DEBUG_", key_of_the_setup, ".rds"))
              file_of_the_old_setup_store <-  file.path(getwd(), "store_of_the_set_up_of_each_library_and_N_of_E5_DEBUG.rds")
              setup_store <-  list()
              if (file.exists(file_of_the_setup_store)) {
                    setup_store <-  readRDS(file_of_the_setup_store)
              } else if (file.exists(file_of_the_old_setup_store)) {
                    setup_store[[key_of_the_setup]] <-  readRDS(file_of_the_old_setup_store)[[key_of_the_setup]]
              }
              setup_kept <-  setup_store[[key_of_the_setup]]
              ## (no floor from a smaller N: each N's search starts from its own equations' count alone, so a count
              ##  that does not rise with N shows a fault of the calculator or the engine, never hidden. The two names
              ##  stay 1, so every reader below is max(count, 1), the count itself. The old floor, kept as comments:)
              fewest_num_chunks_of_sampling_from_the_N_before <-  1
              fewest_num_chunks_of_burnin_from_the_N_before <-  1
              # if (file.exists(output_file)) {
              #       rows_of_the_smaller_N <-  utils::read.csv(output_file, stringsAsFactors = FALSE)
              #       if (all(c("N", "phase", "num_chunks", "math_backend", "seconds_per_leapfrog_step",
              #                 "md5_of_the_library_that_ran_the_layout") %in% names(rows_of_the_smaller_N))) {
              #             md5_of_this_library <-  unname(tools::md5sum(init_object$model_so_file))
              #             rows_of_the_smaller_N <-  rows_of_the_smaller_N[
              #                   (rows_of_the_smaller_N$md5_of_the_library_that_ran_the_layout %in% md5_of_this_library) &
              #                   (rows_of_the_smaller_N$math_backend %in% math_backend) &
              #                   is.finite(rows_of_the_smaller_N$N) & (rows_of_the_smaller_N$N < N) &
              #                   is.finite(rows_of_the_smaller_N$seconds_per_leapfrog_step) &
              #                   (rows_of_the_smaller_N$seconds_per_leapfrog_step > 0), , drop = FALSE]
              #             for (N_smaller in unique(rows_of_the_smaller_N$N)) {
              #                   for (phase_of_the_floor in c("sampling", "burnin")) {
              #                         rows_of_one <-  rows_of_the_smaller_N[(rows_of_the_smaller_N$N == N_smaller) &
              #                                                               (rows_of_the_smaller_N$phase %in% phase_of_the_floor), , drop = FALSE]
              #                         if (nrow(rows_of_one) == 0) next
              #                         fastest_count <-  rows_of_one$num_chunks[which.min(rows_of_one$seconds_per_leapfrog_step)]
              #                         if (phase_of_the_floor == "sampling") {
              #                               fewest_num_chunks_of_sampling_from_the_N_before <-  max(fewest_num_chunks_of_sampling_from_the_N_before, fastest_count)
              #                         } else {
              #                               fewest_num_chunks_of_burnin_from_the_N_before <-  max(fewest_num_chunks_of_burnin_from_the_N_before, fastest_count)
              #                         }
              #                   }
              #             }
              #       }
              # }
              grid_number_of_this_N <-  0
              ## (the check of this library's output against stock at this N, below: NA until it runs)
              relative_difference_of_the_log_density_vs_stock <-  NA_real_
              worst_relative_difference_of_every_derivative_vs_stock <-  NA_real_
              passes_vs_stock <-  NA
              if (!is.null(setup_kept$M_bytes)) {
                    message(paste0("M_bytes/chain and the lp_grad timing of this library at N = ", N,
                                   " read from the set-up store (", basename(file_of_the_setup_store), "), not measured again"))
              }
              M_bytes <-  if (!is.null(setup_kept$M_bytes)) setup_kept$M_bytes else fn_estimate_initial_M_bytes_per_chain(model_so_file = init_object$model_so_file,
                                Stan_data_list                = Stan_data_list_of_the_set_up,
                                n_repeats                     = 1,
                                n_nuisance_owned_by_NicoStan  = n_nuisance_owned_by_NicoStan,
                                n_nuisance_of_a_regular_library  =
                                      fn_n_nuisance_of_a_regular_library_of_auto_chunking_or_0(
                                            init_object  = init_object),
                                                                json_file_path = NULL,
                                                                model_object = NULL,
                                                                init_list = NULL,
                                                                unconstrained_parameter_vector = NULL,
                                                                default_evaluation_point = "zero",
                                                                initial_values_seed = 123,
                                                                max_attempts_for_finite_log_density = 10,
                                                                N_observations = NULL,
                                                                propto = TRUE,
                                                                jacobian = TRUE,
                                                                ## (the chunks of auto-chunking set in the measuring
                                                                ##  child too, 1 chunk, as the burn-in's M call does
                                                                ##  (R_fn_compute_burnin_n_threads_WCP_and_num_chunks.R
                                                                ##  1477-1481): a setting of this process is not seen
                                                                ##  there, and a held block whose function runs only by
                                                                ##  chunks (a simplex's constrain) stops without it)
                                                                N_and_N_chunks_of_auto_chunking = fn_N_and_N_chunks_of_auto_chunking_or_NULL(init_object  = init_object,
                                                                                                                                             N            = N,
                                                                                                                                             N_chunks     = 1))$M_bytes_per_chain
              ## (this N's M_bytes/chain, for the bytes of one chunk, M_bytes_per_chain / N_chunks, at every chunk count
              ##  set below, the layouts' own libraries included)
              init_object$M_bytes_per_chain_of_auto_chunking <-  M_bytes
              ## (the equations' M_bytes/chain is the memory of one gradient of the full data as one piece
              ##  (R_fn_compute_initial_N_chunks.R line 4): the stock library's at this N, so the chunk count rises with N as
              ##  the data does. An auto-chunked library's own M at one chunk grows more slowly than N, and a count from it
              ##  barely rises. Stock's M is measured once per stock library and N and kept on disk, never measured again;
              ##  M_bytes itself stays this library's own: the bytes of one chunk and the rows' M_bytes_per_chain)
              M_bytes_of_the_equations <-  M_bytes
              if (isTRUE(arguments_of_build$auto_chunking)) {
                    stock_library_of_the_equations <-  fn_stock_library_of_the_auto_chunked_cell(arguments_of_build = arguments_of_build)
                    if (is.na(stock_library_of_the_equations$why_it_is_not_used)) {
                          file_of_the_stock_M_bytes <-  file.path(getwd(), paste0("store_of_the_stock_M_bytes_of_E5_DEBUG_",
                                                                                 unname(tools::md5sum(stock_library_of_the_equations$stock_so_file)),
                                                                                 "_N_", N, ".rds"))
                          if (file.exists(file_of_the_stock_M_bytes)) {
                                M_bytes_of_the_equations <-  readRDS(file_of_the_stock_M_bytes)
                          } else {
                                M_bytes_of_the_equations <-  fn_estimate_initial_M_bytes_per_chain(model_so_file = stock_library_of_the_equations$stock_so_file,
                                      Stan_data_list                       = Stan_data_list_of_the_set_up,
                                      n_repeats                            = 1,
                                      n_nuisance_owned_by_NicoStan         = n_nuisance_owned_by_NicoStan,
                                      n_nuisance_of_a_regular_library      = 0,
                                      json_file_path                       = NULL,
                                      model_object                         = NULL,
                                      init_list                            = NULL,
                                      unconstrained_parameter_vector       = NULL,
                                      default_evaluation_point             = "zero",
                                      initial_values_seed                  = 123,
                                      max_attempts_for_finite_log_density  = 10,
                                      N_observations                       = NULL,
                                      propto                               = TRUE,
                                      jacobian                             = TRUE,
                                      N_and_N_chunks_of_auto_chunking      = NULL)$M_bytes_per_chain
                                saveRDS(M_bytes_of_the_equations, paste0(file_of_the_stock_M_bytes, ".part"))
                                file.rename(paste0(file_of_the_stock_M_bytes, ".part"), file_of_the_stock_M_bytes)
                          }
                          message(paste0(math_backend, ", N = ", N, ": the equations' M_bytes/chain is the stock library's, ",
                                         formatC(x = M_bytes_of_the_equations / 1e6, format = "f", digits = 2),
                                         " MB (this library's own at one chunk: ",
                                         formatC(x = M_bytes / 1e6, format = "f", digits = 2), " MB)"))
                    }
              }
              ##  calls of its Stan file, and the L2 cache per core, threads per core and cores of this process's
              ##  CPUs)
              kind_of_tape_of_this_library <-  fn_kind_of_tape_of_Stan_model_from_the_nico_calls_in_its_Stan_file(
                                                     Stan_model_file_path                =
                                                           init_object$Stan_model_file_path,
                                                     BayesMVP_AVX_version_of_Stan_model  =
                                                           init_object$BayesMVP_AVX_version_of_Stan_model)
              topology_of_the_equations <-  fn_read_L3_cache_topology_of_available_CPUs(
                                                                                        CPU_ids_available = NULL,
                                                                                        sysfs_CPU_directory = "/sys/devices/system/cpu")
              L2_cache_and_threads_per_core <-
                    fn_read_threads_per_core_and_L2_cache_size_of_first_CPU_of_this_process(
                                                                                            sysfs_CPU_directory = "/sys/devices/system/cpu")
              N_cores_of_the_equations <-
                    max(1, floor(topology_of_the_equations$N_hardware_threads_available /
                                 L2_cache_and_threads_per_core$N_threads_per_core))
              lp_grad <-  if (!is.null(setup_kept$lp_grad)) setup_kept$lp_grad else fn_seconds_per_lp_grad_call_of_compiled_Stan_model(model_so_file = init_object$model_so_file,
                                JSON_text_of_Stan_data          = JSON_text_of_the_set_up,
                                stop_if_library_already_loaded  = FALSE,
                                n_nuisance_owned_by_NicoStan    = n_nuisance_owned_by_NicoStan,
                                n_nuisance_of_a_regular_library  =
                                      fn_n_nuisance_of_a_regular_library_of_auto_chunking_or_0(
                                            init_object  = init_object),
                                auto_chunking                   = isTRUE(init_object$auto_chunking),
                                BridgeStan_model_already_built_from_the_same_JSON_text  = NULL,
                                fn_whether_the_repeated_calls_are_needed                = NULL,
                                                                             seconds_of_repeated_calls = 0.1,
                                                                             n_batches = 5,
                                                                             unconstrained_parameter_vector = NULL,
                                                                             propto = TRUE,
                                                                             jacobian = TRUE,
                                                                             seed = 123,
                                                                             measure_the_memory_of_one_gradient_in_this_R_process = FALSE)
              ## (the set-up of this library and N kept for its later passes, when it was measured here)
              if (is.null(setup_kept$M_bytes)) {
                    setup_store_now <-  setup_store
                    if (file.exists(file_of_the_setup_store)) setup_store_now <-  readRDS(file_of_the_setup_store)
                    setup_store_now[[key_of_the_setup]]$M_bytes <-  M_bytes
                    setup_store_now[[key_of_the_setup]]$lp_grad <-  lp_grad
                    saveRDS(setup_store_now, paste0(file_of_the_setup_store, ".part"))
                    file.rename(paste0(file_of_the_setup_store, ".part"), file_of_the_setup_store)
              }
              L_and_N_iter <-  fn_L_and_N_iter_of_each_timed_call_from_seconds_per_lp_grad_call(
                                     seconds_per_lp_grad_call     = lp_grad$seconds_per_lp_grad_call,
                                     target_seconds_of_long_call  = target_seconds_of_timed_call,
                                     L_preferred                  = L_preferred,
                                     L_may_be_lowered_when_the_fewest_iterations_last_longer_than_the_target =
                                     L_may_be_lowered_when_the_fewest_iterations_last_longer_than_the_target,
                                                                                                fewest_iterations_of_long_call = 1,
                                                                                                n_iterations_of_short_call = 0)
              ## (the iterations of each phase's timed calls: from the lp_grad time, then more if a call is
              ##  shorter than minimum_seconds_of_timed_call at full load)
              ## (a bounded call is sized from one iteration at full load, not a serial speed estimate)
              N_iter_of_sampling_calls <-  if (is.finite(maximum_seconds_of_each_sampling_timed_call)) 1 else
                                                L_and_N_iter$N_iter_of_long_call
              N_iter_of_burnin_calls <-  L_and_N_iter$N_iter_of_long_call
              ## (the untimed iteration's leapfrog steps, as saved in the rows)
              L_of_the_untimed_warm_up_iteration_of_the_rows <-  L_and_N_iter$L
              if (!is.null(L_of_the_untimed_warm_up_iteration)) {
                    L_of_the_untimed_warm_up_iteration_of_the_rows <-  L_of_the_untimed_warm_up_iteration
              }
              ## (the fastest full calls so far of this N and math backend, for the screening by a short call)
              fastest_seconds_per_draw_of_sampling_so_far <-  Inf
              fastest_seconds_per_iteration_of_burnin_so_far <-
                    fn_fastest_seconds_per_iteration_of_burnin_saved_by_this_process(N, math_backend)
              ##
              ## ---- (4) the sampling layouts (n_chains_sampling / N_threads/chain chains: every CPU is used):
              ##
              ## (the memory available now, from /proc/meminfo on Linux: a layout whose gradients cannot fit in
              ##  it is not timed, see below; Inf where it cannot be read)
              bytes_of_memory_available <-  Inf
              if (file.exists("/proc/meminfo")) {
                    line_of_memory_available <-  grep("^MemAvailable:", readLines("/proc/meminfo"), value = TRUE)
                    if (length(line_of_memory_available) == 1) {
                          bytes_of_memory_available <-  1024 * as.numeric(gsub("[^0-9]", "",
                                                                                line_of_memory_available))
                    }
              }
              # for (threads_per_chain in threads_per_chain_of_sampling_layouts) {
              threads_per_chain_of_sampling_layouts_of_this_case <-  threads_per_chain_of_sampling_layouts
              if (sampling_search_is_finished) threads_per_chain_of_sampling_layouts_of_this_case <-  c()
              for (threads_per_chain in threads_per_chain_of_sampling_layouts_of_this_case) {

                    # n_chains <-  n_chains_sampling / threads_per_chain
                    ## (the same chains at every N_threads/chain: the one grid of chains x threads per chain of
                    ##  both phases)
                    n_chains <-  n_chains_sampling
                    equations <-  fn_compute_sampling_num_chunks_for_CPUs_of_this_process(M_bytes_per_chain       = M_bytes_of_the_equations,
                                                                                          n_chains_sampling       = n_chains,
                                                                                          n_threads_WCP_sampling  = threads_per_chain,
                                                                                          gradient_type           = "autodiff")
                    # num_chunks_from_equations <-  2^ceiling(log2(max(1, equations$N_chunks)))
                    ## (his calculator's own N_chunks, already a power of 2: R_fn_compute_initial_N_chunks.R:625)
                    num_chunks_from_equations <-  equations$N_chunks
                    fewest_num_chunks_from_the_N_before <-  fewest_num_chunks_of_sampling_from_the_N_before
                    ## (a search already started for these chains and threads: the equations' N_chunks saved with
                    ##  its rows, so that the grid, and hence the search's path, is the same as before it stopped)
                    rows_saved_of_these_threads <-  fn_saved_rows_of_layouts(rows_saved_of_the_case,
                                                                             "sampling",
                                                                             n_chains,
                                                                             threads_per_chain,
                                                                             NULL)
                    if (!is.null(rows_saved_of_these_threads) &&
                        is.finite(rows_saved_of_these_threads$num_chunks_from_equations[1])) {
                          num_chunks_from_equations <-  rows_saved_of_these_threads$num_chunks_from_equations[1]
                    }
                    # num_chunks_of_grid <-  fn_num_chunks_of_grid(threads_per_chain, num_chunks_from_equations,
                    #                                              most_num_chunks, N)
                    num_chunks_of_grid <-  fn_num_chunks_of_grid(threads_per_chain, N)
                    chunk_search_of_this_grid <-  chunk_search_from_the_equations &&
                                                  isTRUE(is.finite(num_chunks_from_equations))
                    if (chunk_search_of_this_grid) {
                          X <-  round(num_chunks_from_equations)
                          ## (never below the fastest count of the smaller N, Enzo 9 Dec 15:34; stock's one chunk aside)
                          if (isTRUE(most_num_chunks_of_the_chunk_search > 1)) X <-  max(X, fewest_num_chunks_from_the_N_before)
                          ## (an X above the most chunks N allows, e.g. 1110 at N 324, would leave the grid below empty and
                          ##  no layout saved: X is capped at the largest power of 2 not above that limit, so the search
                          ##  starts from the most chunks N allows; an X within the limit is left as it is)
                          limit_of_the_chunks <-  min(N, most_num_chunks_of_the_chunk_search)
                          if (is.finite(limit_of_the_chunks) && X > limit_of_the_chunks && limit_of_the_chunks >= 1) {
                                X <-  2^floor(log2(limit_of_the_chunks))
                          }
                          ## (X, the calculator's own count, is timed first, then X/2 and 2X on either side of it;
                          ##  the search then goes on from whichever of the three is fastest, in that one direction)
                          num_chunks_of_grid <-  c(X, floor(X / 2), 2 * X)
                          # num_chunks_of_grid <-  sort(unique(num_chunks_of_grid[
                          #       (num_chunks_of_grid >= max(1, threads_per_chain)) &
                          #       (num_chunks_of_grid <= min(N, most_num_chunks_of_the_chunk_search))]))
                          num_chunks_of_grid <-  unique(num_chunks_of_grid[
                                (num_chunks_of_grid >= max(1, threads_per_chain, fewest_num_chunks_from_the_N_before)) &
                                (num_chunks_of_grid <= min(N, most_num_chunks_of_the_chunk_search))])
                    }
                    ## (stock, most N_chunks 1: its one layout, whatever X is, e.g. X = 8 gives the grid 4, 8, 16, all
                    ##  above 1, so otherwise no layout runs and no row is saved)
                    if (isTRUE(most_num_chunks_of_the_chunk_search <= 1)) num_chunks_of_grid <-  1
                    ## (the first counts of the chunk search, X, X/2 and 2X as the bounds leave them, kept once here,
                    ##  before any count is appended to the grid: the search's direction is read from these alone, so
                    ##  a count appended after an X/2 or 2X dropped at the bounds is never taken for one of them)
                    first_counts_of_the_chunk_search <-  num_chunks_of_grid
                    ## (a later pass of this library and N: the counts its first pass timed in this grid, from the
                    ##  set-up store, each timed once more, with no search and no doubling; the grids of an N are
                    ##  numbered in the order they run, so the sampling grid and a burn-in grid are kept apart)
                    grid_number_of_this_N <-  grid_number_of_this_N + 1
                    key_of_the_counts <-  paste0("counts_of_grid_", grid_number_of_this_N, "_", n_chains, "_chains_x_",
                                                 threads_per_chain, "_threads")
                    # counts_of_the_first_pass_reused <-  !is.null(setup_kept[[key_of_the_counts]])
                    ## (a stored grid only when its first count is this pass's X: counts stored before the calculator
                    ##  changed never replace its X, e.g. SV at N 3975 searched from a stored 16 whilst X was 8)
                    counts_of_the_first_pass_reused <-  !is.null(setup_kept[[key_of_the_counts]]) &&
                                                        isTRUE(setup_kept[[key_of_the_counts]][1] == num_chunks_of_grid[1])
                    if (counts_of_the_first_pass_reused) {
                          # num_chunks_of_grid <-  setup_kept[[key_of_the_counts]]
                          ## (and never a stored count below the floor of the smaller N)
                          num_chunks_of_grid <-  setup_kept[[key_of_the_counts]][
                                setup_kept[[key_of_the_counts]] >= fewest_num_chunks_from_the_N_before]
                          ## (no limit on N_chunks, only the search's seconds: the first pass's counts are timed again,
                          ##  and the search goes on from them, so a fastest largest (or smallest) count is doubled (or
                          ##  halved) on, as on the first pass; its first counts are the stored grid's leading ones, X, X/2
                          ##  and 2X as the first pass kept them)
                          # chunk_search_of_this_grid <-  FALSE
                          first_counts_of_the_chunk_search <-  utils::head(num_chunks_of_grid,
                                                                           length(first_counts_of_the_chunk_search))
                          message(paste0("Stan, N = ", N, ", ", n_chains, " chains: the chunk counts of the first pass (",
                                         paste(num_chunks_of_grid, collapse = ", "), "), read from the set-up store, the search going on from them"))
                    }
                    ## (the check of the output against stock, once for each library and N, on its first pass: the log
                    ##  density and every derivative of the chunked library at the first count of the grid (the
                    ##  calculator's X), at the point of the lp_grad timing, against the stock library at the same point;
                    ##  log density 1e-6 and every derivative 1e-4, each relative to max(1, |stock|), as in
                    ##  R_fn_check_the_value_and_every_derivative_of_an_auto_chunked_library.R; on every row of the N)
                    ## (and at a first count of 1, when that one chunk runs on the auto-chunked library itself)
                    if (library_is_auto_chunked && (grid_number_of_this_N == 1) && is.null(setup_kept$check_vs_stock) &&
                        !is.null(lp_grad$gradient_of_the_first_call) &&
                        (isTRUE(num_chunks_of_grid[1] > 1) ||
                         (isTRUE(num_chunks_of_grid[1] == 1) &&
                          isFALSE(one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library)))) {
                          stock_library_of_the_check <-  fn_stock_library_of_the_auto_chunked_cell(arguments_of_build = arguments_of_build)
                          if (is.na(stock_library_of_the_check$why_it_is_not_used)) {
                                fn_set_the_chunks_of_auto_chunking_of_the_library(init_object = init_object, N = N, N_chunks = num_chunks_of_grid[1])
                                JSON_text_of_the_check <-  sub(pattern = "^\\s*\\{",
                                                               replacement = paste0("{\"N_chunks_of_auto_chunking\": ", as.integer(num_chunks_of_grid[1]), ", "),
                                                               x = fn_JSON_text_of_Stan_data_list_with_the_chunks_of_N_chunks(JSON_text_of_Stan_data_list = JSON_text,
                                                                                                                              N = N,
                                                                                                                              N_chunks = num_chunks_of_grid[1]))
                                ## (stock's side of the check, kept once for the stock library and N: its point, log density
                                ##  and gradient; a chunked library built again is checked at that same point, stock never
                                ##  called again)
                                file_of_the_stock_reference <-  file.path(getwd(), paste0("store_of_the_stock_reference_of_E5_DEBUG_",
                                                                                         unname(tools::md5sum(stock_library_of_the_check$stock_so_file)),
                                                                                         "_N_", N, ".rds"))
                                stock_reference <-  NULL
                                if (file.exists(file_of_the_stock_reference)) stock_reference <-  readRDS(file_of_the_stock_reference)
                                ## (align parameter order between stock and chunked libraries by unconstrained parameter
                                ##  names via NicoStan's own reader, e.g. when _nuisance_first.stan reorders parameters {};
                                ##  stock_reference stays in stock order and stock is never re-run)
                                names_of_stock <-  callr::r(function(fn, so, json) fn(model_so_file = so, JSON_text_of_Stan_data = json, points = list())$unconstrained_parameter_names,
                                                            list(fn = NicoStan:::fn_log_density_and_gradient_of_compiled_Stan_model_at_points,
                                                                 so = stock_library_of_the_check$stock_so_file,
                                                                 json = JSON_text))
                                names_of_chunked <-  callr::r(function(fn, so, json) fn(model_so_file = so, JSON_text_of_Stan_data = json, points = list())$unconstrained_parameter_names,
                                                              list(fn = NicoStan:::fn_log_density_and_gradient_of_compiled_Stan_model_at_points,
                                                                   so = init_object$model_so_file,
                                                                   json = JSON_text_of_the_check))
                                order_of_stock_in_chunked <-  match(names_of_stock, names_of_chunked)
                                if ((length(names_of_stock) != length(names_of_chunked)) || anyNA(order_of_stock_in_chunked)) {
                                      stop(paste0("CHECK vs stock: unconstrained parameter names of stock (",
                                                  length(names_of_stock), ") and chunked (", length(names_of_chunked),
                                                  ") do not match (", sum(is.na(order_of_stock_in_chunked)), " missing)."))
                                }
                                if (!is.null(stock_reference)) {
                                      point_stock_of_the_check <-  stock_reference$point
                                      point_chunked_of_the_check <-  numeric(length(point_stock_of_the_check))
                                      point_chunked_of_the_check[order_of_stock_in_chunked] <-  point_stock_of_the_check
                                } else {
                                      point_chunked_of_the_check <-  lp_grad$point_of_the_first_call
                                      point_stock_of_the_check <-  point_chunked_of_the_check[order_of_stock_in_chunked]
                                }
                                chunked_of_the_check <-  fn_seconds_per_lp_grad_call_of_compiled_Stan_model(model_so_file = init_object$model_so_file,
                                                                                                           JSON_text_of_Stan_data = JSON_text_of_the_check,
                                                                                                           stop_if_library_already_loaded = FALSE,
                                                                                                           n_nuisance_owned_by_NicoStan = n_nuisance_owned_by_NicoStan,
                                                                                                           n_nuisance_of_a_regular_library = fn_n_nuisance_of_a_regular_library_of_auto_chunking_or_0(init_object = init_object),
                                                                                                           auto_chunking = TRUE,
                                                                                                           BridgeStan_model_already_built_from_the_same_JSON_text = NULL,
                                                                                                           fn_whether_the_repeated_calls_are_needed = function(seconds_per_lp_grad_call) FALSE,
                                                                                                           seconds_of_repeated_calls = 0.1,
                                                                                                           n_batches = 5,
                                                                                                           unconstrained_parameter_vector = point_chunked_of_the_check,
                                                                                                           propto = TRUE,
                                                                                                           jacobian = TRUE,
                                                                                                           seed = 123,
                                                                                                           measure_the_memory_of_one_gradient_in_this_R_process = FALSE)
                                fn_set_the_chunks_of_auto_chunking_of_the_library(init_object = init_object, N = N, N_chunks = 1)
                                stock_of_the_check <-  if (!is.null(stock_reference)) stock_reference else fn_seconds_per_lp_grad_call_of_compiled_Stan_model(model_so_file = stock_library_of_the_check$stock_so_file,
                                                                                                         JSON_text_of_Stan_data = JSON_text,
                                                                                                         stop_if_library_already_loaded = FALSE,
                                                                                                         n_nuisance_owned_by_NicoStan = n_nuisance_owned_by_NicoStan,
                                                                                                         n_nuisance_of_a_regular_library = 0,
                                                                                                         auto_chunking = FALSE,
                                                                                                         BridgeStan_model_already_built_from_the_same_JSON_text = NULL,
                                                                                                         fn_whether_the_repeated_calls_are_needed = function(seconds_per_lp_grad_call) FALSE,
                                                                                                         seconds_of_repeated_calls = 0.1,
                                                                                                         n_batches = 5,
                                                                                                         unconstrained_parameter_vector = point_stock_of_the_check,
                                                                                                         propto = TRUE,
                                                                                                         jacobian = TRUE,
                                                                                                         seed = 123,
                                                                                                         measure_the_memory_of_one_gradient_in_this_R_process = FALSE)
                                values_chunked <-  c(chunked_of_the_check$log_density, chunked_of_the_check$gradient_of_the_first_call[order_of_stock_in_chunked])
                                values_stock <-  c(stock_of_the_check$log_density, stock_of_the_check$gradient_of_the_first_call)
                                if (is.null(stock_reference)) {
                                      saveRDS(list(point = point_stock_of_the_check,
                                                   log_density = stock_of_the_check$log_density,
                                                   gradient_of_the_first_call = stock_of_the_check$gradient_of_the_first_call),
                                              paste0(file_of_the_stock_reference, ".part"))
                                      file.rename(paste0(file_of_the_stock_reference, ".part"), file_of_the_stock_reference)
                                }
                                if (length(values_chunked) == length(values_stock)) {
                                      relative_differences <-  abs(values_chunked - values_stock) / pmax(1, abs(values_stock))
                                      relative_difference_of_the_log_density_vs_stock <-  relative_differences[1]
                                      worst_relative_difference_of_every_derivative_vs_stock <-  max(c(0, relative_differences[-1]))
                                      passes_vs_stock <-  (relative_difference_of_the_log_density_vs_stock <= 1e-6) &&
                                                          (worst_relative_difference_of_every_derivative_vs_stock <= 1e-4)
                                }
                                message(paste0("CHECK vs stock, N = ", N, ", ", num_chunks_of_grid[1], " chunks: log density ",
                                               signif(relative_difference_of_the_log_density_vs_stock, 3), ", worst derivative ",
                                               signif(worst_relative_difference_of_every_derivative_vs_stock, 3), ": ",
                                               if (isTRUE(passes_vs_stock)) "PASS" else "FLAG"))
                                ## (the check's result kept with the set-up of this library and N, so every later pass
                                ##  fills its rows from it: no call made again, stock not run again)
                                setup_store_now <-  setup_store
                                if (file.exists(file_of_the_setup_store)) setup_store_now <-  readRDS(file_of_the_setup_store)
                                setup_store_now[[key_of_the_setup]]$check_vs_stock <-  list(relative_difference_of_the_log_density_vs_stock = relative_difference_of_the_log_density_vs_stock,
                                                                                            worst_relative_difference_of_every_derivative_vs_stock = worst_relative_difference_of_every_derivative_vs_stock,
                                                                                            passes_vs_stock = passes_vs_stock,
                                                                                            num_chunks = num_chunks_of_grid[1])
                                saveRDS(setup_store_now, paste0(file_of_the_setup_store, ".part"))
                                file.rename(paste0(file_of_the_setup_store, ".part"), file_of_the_setup_store)
                          }
                    } else if (library_is_auto_chunked && (grid_number_of_this_N == 1) && !is.null(setup_kept$check_vs_stock)) {
                          ## (a later pass: the first pass's check of this library and N, read from the set-up store)
                          relative_difference_of_the_log_density_vs_stock <-  setup_kept$check_vs_stock$relative_difference_of_the_log_density_vs_stock
                          worst_relative_difference_of_every_derivative_vs_stock <-  setup_kept$check_vs_stock$worst_relative_difference_of_every_derivative_vs_stock
                          passes_vs_stock <-  setup_kept$check_vs_stock$passes_vs_stock
                          message(paste0("CHECK vs stock, N = ", N, ", ", setup_kept$check_vs_stock$num_chunks, " chunks (read from the set-up store): ",
                                         if (isTRUE(passes_vs_stock)) "PASS" else "FLAG"))
                    }
                    TP_iter_of_grid <-  c()
                    index_of_num_chunks <-  1
                    while (index_of_num_chunks <= length(num_chunks_of_grid)) {
                          layout <-  data.frame( n_chains       = n_chains,
                                                 n_threads_WCP  = threads_per_chain,
                                                 num_chunks     = num_chunks_of_grid[index_of_num_chunks])
                          ## (an AUTO-CHUNKING library with its reduce_sum on: both take the layout's num_chunks)
                          if (library_is_auto_chunked &&
                              isTRUE(arguments_of_build$auto_chunking_with_reduce_sum)) {
                                layout$num_chunks_of_auto_chunking <-  layout$num_chunks
                          }
                          ## (a layout whose chains' gradients need more than 70% of the memory available, i.e.
                          ##  N_chains x M_bytes_per_chain / N_chunks, is not timed, so that the machine never
                          ##  runs out of memory, e.g. the unchunked Stan math layouts with 180 chains at
                          ##  N = 200,000; it is named in the log and has no row)
                          bytes_of_the_gradients_of_the_layout <-  n_chains * M_bytes / layout$num_chunks
                          if (bytes_of_the_gradients_of_the_layout > 0.7 * bytes_of_memory_available) {
                                message(paste0("  ", n_chains, " x ", threads_per_chain, " / ", layout$num_chunks,
                                               ": not timed, its gradients need about ",
                                               round(bytes_of_the_gradients_of_the_layout / 1e9), " GB of the ",
                                               round(bytes_of_memory_available / 1e9), " GB available"))
                                index_of_num_chunks <-  index_of_num_chunks + 1
                                next
                          }
                          if (library_is_auto_chunked && !missing(sampling_counts_of_the_check) &&
                              !is.null(sampling_counts_of_the_check)) {
                                counts_of_N <-  sampling_counts_of_the_check[[N_name]]
                                if (layout$num_chunks %in% counts_of_N$skipped) {
                                      message("Not timed at the sampling memory limit: N = ", N_name,
                                              ", chunks = ", layout$num_chunks)
                                      index_of_num_chunks <-  index_of_num_chunks + 1
                                      next
                                }
                                if (!layout$num_chunks %in% counts_of_N$sealed ||
                                    n_chains != counts_of_N$chains || threads_per_chain != 1L) {
                                      stop("Untested sampling layout at N = ", N_name,
                                           ", chunks = ", layout$num_chunks)
                                }
                          }
                          ## (a layout already timed by a full call and saved: its row is used, never timed again)
                          saved_rows_of_this_layout <-  fn_saved_rows_of_layouts(rows_saved_of_the_case,
                                                                                 "sampling",
                                                                                 n_chains,
                                                                                 threads_per_chain,
                                                                                 layout$num_chunks)
                          if (!is.null(saved_rows_of_this_layout)) {
                                saved_row <-  saved_rows_of_this_layout[nrow(saved_rows_of_this_layout), ]
                                step_of_saved_row <-  if ("seconds_per_leapfrog_step" %in% names(saved_row)) saved_row$seconds_per_leapfrog_step else NA_real_
                                TP_iter_of_saved_row <-  if (isTRUE(step_of_saved_row > 0)) saved_row$n_chains / step_of_saved_row else NA_real_
                                draw_of_saved_row <-  if (isTRUE(step_of_saved_row > 0)) step_of_saved_row / saved_row$n_chains else NA_real_
                                # message(paste0("  sampling ", n_chains, " x ", threads_per_chain, " / ",
                                #                layout$num_chunks, ": already timed (saved at ",
                                #                saved_row$saved_at, ", TP_iter ",
                                #                formatC(saved_row$TP_iter, format = "f", digits = 2),
                                #                "): not timed again"))
                                message(paste0("  sampling ", n_chains, " x ", threads_per_chain, " / ",
                                               layout$num_chunks, ": already timed (saved at ",
                                               saved_row$saved_at, ", ",
                                               formatC(step_of_saved_row, format = "e", digits = 4),
                                               " s per leapfrog step): not timed again"))
                                # fastest_seconds_per_draw_of_sampling_so_far <-
                                #       min(fastest_seconds_per_draw_of_sampling_so_far,
                                #           saved_row$seconds_per_draw_over_all_chains, na.rm = TRUE)
                                fastest_seconds_per_draw_of_sampling_so_far <-
                                      min(fastest_seconds_per_draw_of_sampling_so_far,
                                          draw_of_saved_row, na.rm = TRUE)
                                # if (isTRUE(saved_row$seconds_per_iteration > 0)) {
                                #       ## (a row saved per leapfrog step sizes the next call at this library's L)
                                #       seconds_per_iteration_of_the_saved_row <-  if (isTRUE(saved_row$time_unit == "seconds per leapfrog step"))
                                #                                                        saved_row$seconds_per_leapfrog_step * L_and_N_iter$L else saved_row$seconds_per_iteration
                                if (isTRUE(step_of_saved_row > 0)) {
                                      seconds_per_iteration_of_the_saved_row <-  step_of_saved_row * L_and_N_iter$L
                                      N_iter_of_sampling_calls <-  max(1, round(
                                            seconds_aimed_at_by_the_call_after_a_saved_layout /
                                            seconds_per_iteration_of_the_saved_row))
                                }
                                all_rows[[length(all_rows) + 1]] <-  saved_row
                                # TP_iter_of_grid <-  c(TP_iter_of_grid, saved_row$TP_iter)
                                TP_iter_of_grid <-  c(TP_iter_of_grid, TP_iter_of_saved_row)
                                ## (the largest N_chunks is the fastest: twice it is timed too, as below)
                                if (chunk_search_of_this_grid && (index_of_num_chunks == length(num_chunks_of_grid))) {
                                      num_chunks_of_grid <-  fn_num_chunks_of_grid_with_the_next_count_of_the_chunk_search(
                                            num_chunks_of_grid               = num_chunks_of_grid,
                                            index_of_num_chunks              = index_of_num_chunks,
                                            TP_iter_of_grid                  = TP_iter_of_grid,
                                            first_counts_of_the_chunk_search = first_counts_of_the_chunk_search,
                                            all_rows                         = all_rows,
                                            N                                = N,
                                            threads_per_chain                = threads_per_chain)
                                ## (a halved count below the floor of the smaller N is never timed: the search ends there)
                                num_chunks_of_grid <-  num_chunks_of_grid[num_chunks_of_grid >= fewest_num_chunks_from_the_N_before]
## (no count limit, only time: a later pass that reuses the first pass's counts also doubles past its largest
##  count whilst it is within 10% of the fastest, until a count is at least 10% slower or the 5 minutes; it was
##  the first pass only)
} else if ((index_of_num_chunks == length(num_chunks_of_grid)) &&
                                    # (which.max(TP_iter_of_grid) == length(TP_iter_of_grid)) &&
                                    ##  of the fastest)
                                    fn_the_largest_is_doubled_again(TP_iter_of_grid)) {
                                      # if (ceiling(N / (2 * num_chunks_of_grid[index_of_num_chunks])) ==
                                      #     ceiling(N / num_chunks_of_grid[index_of_num_chunks])) {
                                      ## (twice the chunks would be more chunks than N: the doublings end here)
                                      if ((!missing(most_num_chunks_of_grid)) &&
                                          (2 * num_chunks_of_grid[index_of_num_chunks] >
                                             most_num_chunks_of_grid)) {
                                            ## (the most chunks of the grid, e.g. 1 with no chunking at all:
                                            ##  the doublings end here, and the search is finished)
                                      } else if (2 * num_chunks_of_grid[index_of_num_chunks] > N) {
                                            ## (at most N chunks: no count past this one exists, the doublings
                                            ##  end here, and the search is finished)
                                            # sampling_line_not_bracketed <-  TRUE
                                            # fn_write_unbracketed_line(N,
                                            #                           math_backend,
                                            #                           "sampling",
                                            #                           n_chains,
                                            #                           threads_per_chain,
                                            #                           num_chunks_of_grid[index_of_num_chunks])
                                      } else {
                                            num_chunks_of_grid <-  c(num_chunks_of_grid,
                                                                     2 * num_chunks_of_grid[index_of_num_chunks])
                                      }
                                }
                                index_of_num_chunks <-  index_of_num_chunks + 1
                                next
                          }
                          ## (the library that runs this layout: the cell's stock library for a one-chunk layout of
                          ##  an AUTO-CHUNKING library, which is given no count of auto-chunking; the cell's own
                          ##  library otherwise)
                          library_of_the_layout <-  fn_library_that_runs_the_layout(num_chunks = layout$num_chunks)
                          layout_given_to_the_library <-  layout
                          if (library_of_the_layout$runs_on_the_stock_library) {
                                layout_given_to_the_library$num_chunks_of_auto_chunking <-  NULL
                          }
                          wall_start_of_the_layout <-  proc.time()[["elapsed"]]
                          ## (the leapfrog steps of this layout's timed call: L, fewer only when one iteration at
                          ##  L lasts longer than maximum_seconds_of_each_sampling_timed_call; see below)
                          L_of_the_timed_call <-  L_and_N_iter$L
                          ## (the screening: a chunked layout first gets a short call, and keeps it only when it
                          ##  is more than the fraction slower than the fastest full call so far; otherwise it
                          ##  gets the full timed call below, its iterations sized from the short call's speed)
                          timed_with_the_short_call_only <-  FALSE
                          seconds_spent_on_the_short_call <-  0
                          ## (the short call's own measure, saved for every layout that had one, so that the short
                          ##  and the full call of each layout timed both ways can be compared)
                          seconds_per_draw_or_iteration_of_the_short_call <-  NA_real_
                          ## (a later pass of this library and N: the short call and sizing calls of this count are set
                          ##  up once, by the first pass, and the call they ended with is read from the set-up store,
                          ##  so that this pass makes only its timed call, sized from it by the runner as always)
                          key_of_the_short_timing <-  paste0("short_timing_of_", n_chains, "_x_", threads_per_chain, "_",
                                                             layout$num_chunks)
                          short_timing_kept <-  setup_kept[[key_of_the_short_timing]]
                          ## (in the ground truth every layout gets its short call, which sizes its full call; it
                          ##  screens as above only when a full call is already timed)
                          ## (the short and timed calls of this layout; a stop in them is kept, and handled below)
                          stop_of_the_layout <-  tryCatch({
                          # if (screening_is_on && (layout$num_chunks > 1) &&
                          #     is.finite(fastest_seconds_per_draw_of_sampling_so_far)) {
                          if (screening_is_on &&
                              (is_the_ground_truth || ((layout$num_chunks > 1) &&
                                                       is.finite(fastest_seconds_per_draw_of_sampling_so_far)))) {
                                # N_iter_of_the_short_call <-  max(1, floor(N_iter_of_sampling_calls *
                                #                                           seconds_of_short_call /
                                #                                           target_seconds_of_timed_call))
                                ## (the ground truth: one untimed iteration of this layout at full load sizes its
                                ##  timed call; it is never a result, and every layout still gets its timed call)
                                N_iter_of_the_short_call <-  if (is_the_ground_truth) 1 else
                                                                  max(1, floor(N_iter_of_sampling_calls *
                                                                               seconds_of_short_call /
                                                                               target_seconds_of_timed_call))
                                seconds_spent_on_the_short_call <-  system.time({
                                short_timing <-  if (!is.null(short_timing_kept)) short_timing_kept else fn_time_sampling_of_Stan_model_for_each_layout(init_object = library_of_the_layout$init_object,
                                      Stan_data_list                        = Stan_data_list,
                                      # layouts                               = layout,
                                      layouts                               = layout_given_to_the_library,
                                      time_layout_in_one_call               = TRUE,
                                      n_iterations_of_long_call             = N_iter_of_the_short_call,
                                      n_iterations_of_untimed_warm_up_call  = 0,
                                      L_main                                = if (is_the_ground_truth) 1L else
                                                                                    L_of_the_timed_call,
                                      JSON_text_of_Stan_data_list           = JSON_text,
                                      fn_snapshot_hardware_counters         = fn_snapshot_hardware_counters,
                                      initial_values_of_the_chains          =
                                            initial_values_of_the_chains_of_each_N[[as.character(N)]],
                                      nuisance_metric_of_the_timings        =
                                            nuisance_metric_of_the_sampling_timings,
                                      L_of_the_untimed_iterations           = L_of_the_untimed_warm_up_iteration,
                                      minimum_seconds_per_timing = 0,
                                      n_iterations_of_short_call = 1,
                                      eps_main = 1e-11,
                                      pass_the_data_to_the_sampler_as_JSON_text_instead_of_a_file = FALSE)
                                })[["elapsed"]]
                                if (!isTRUE(all(short_timing$n_divergent_transitions_of_timed_calls == 0))) {
                                      stop(paste0(math_backend, ", N = ", N, ", sampling ", n_chains, " x ",
                                                  threads_per_chain, ", ", layout$num_chunks, " chunks: ",
                                                  short_timing$n_divergent_transitions_of_timed_calls,
                                                  " divergent transition(s) in the short call."))
                                }
                                seconds_per_draw_or_iteration_of_the_short_call <-
                                      short_timing$seconds_per_draw_over_all_chains
                                seconds_of_the_short_call <-  short_timing$seconds_per_iteration *
                                                              N_iter_of_the_short_call
                                message(paste0("  sampling ", n_chains, " x ", threads_per_chain, " / ",
                                               layout$num_chunks, ", short call: ",
                                               formatC(seconds_of_the_short_call, format = "f", digits = 2),
                                               " s"))
                                if ((layout$num_chunks > 1) &&
                                    ## (both sides per leapfrog step, the unit of seconds_per_leapfrog_step)
                                    isTRUE(short_timing$seconds_per_draw_over_all_chains /
                                           short_timing$L_of_the_timed_call[1] >
                                           most_ratio_to_the_fastest_for_the_full_call *
                                           fastest_seconds_per_draw_of_sampling_so_far)) {
                                      timing <-  short_timing
                                      L_of_the_timed_call <-  short_timing$L_of_the_timed_call[1]
                                      timed_with_the_short_call_only <-  TRUE
                                } else if (is_the_ground_truth) {
                                      ## (a second untimed sizing call of about 0.25 s, so that every chain runs
                                      ##  beside the others as in the timed call: one iteration alone overlaps too
                                      ##  little, e.g. 0.08 s against 0.23 s per iteration at full load, hierarchical
                                      ##  N = 50,000, 180 x 1 / 1; it is never a result)
                                      ## (aimed at 0.5 s, repeated until it lasts at least 0.4 s: the first calls of a fresh
                                      ##  library are slower per iteration than its later calls, e.g. Weibull v2 AVX-512,
                                      ##  N = 50,000, 180 x 1 / 1: short call 0.02 s, a second sizing call of 15 iterations in
                                      ##  0.08 s, then the timed call of 144 iterations in 0.46 s)
                                      for (sizing_call in seq_len(if (is.null(short_timing_kept)) 4 else 0)) {
                                        if (isTRUE(short_timing$seconds_per_iteration >= 0.4)) break
                                        N_iter_of_the_second_sizing_call <-  max(1, round(0.5 / short_timing$seconds_per_iteration))
                                        short_timing <-  fn_time_sampling_of_Stan_model_for_each_layout(
                                              # init_object                           = init_object,
                                              init_object                           = library_of_the_layout$init_object,
                                              Stan_data_list                        = Stan_data_list,
                                              # layouts                               = layout,
                                              layouts                               = layout_given_to_the_library,
                                              time_layout_in_one_call               = TRUE,
                                              n_iterations_of_long_call             = N_iter_of_the_second_sizing_call,
                                              n_iterations_of_untimed_warm_up_call  = 0,
                                              L_main                                = 1L,
                                              JSON_text_of_Stan_data_list           = JSON_text,
                                              fn_snapshot_hardware_counters         = fn_snapshot_hardware_counters,
                                              initial_values_of_the_chains          =
                                                    initial_values_of_the_chains_of_each_N[[as.character(N)]],
                                              nuisance_metric_of_the_timings        = nuisance_metric_of_the_sampling_timings,
                                              L_of_the_untimed_iterations           = L_of_the_untimed_warm_up_iteration,
                                              minimum_seconds_per_timing = 0,
                                              n_iterations_of_short_call = 1,
                                              eps_main = 1e-11,
                                              pass_the_data_to_the_sampler_as_JSON_text_instead_of_a_file = FALSE)
                                        seconds_of_the_second_sizing_call <-  short_timing$seconds_per_iteration *
                                                                              N_iter_of_the_second_sizing_call
                                        message(paste0("  sampling ", n_chains, " x ", threads_per_chain, " / ", layout$num_chunks,
                                                       ", second untimed sizing call: ", N_iter_of_the_second_sizing_call,
                                                       " iterations, ", formatC(seconds_of_the_second_sizing_call, format = "f",
                                                                                digits = 2), " s"))
                                        if (isTRUE(seconds_of_the_second_sizing_call >= 0.4)) break
                                      }
                                      ## (the call the sizing ended with, kept for the later passes of this library and N)
                                      if (is.null(short_timing_kept)) {
                                            setup_store_now <-  setup_store
                                            if (file.exists(file_of_the_setup_store)) setup_store_now <-  readRDS(file_of_the_setup_store)
                                            setup_store_now[[key_of_the_setup]][[key_of_the_short_timing]] <-  short_timing
                                            saveRDS(setup_store_now, paste0(file_of_the_setup_store, ".part"))
                                            file.rename(paste0(file_of_the_setup_store, ".part"), file_of_the_setup_store)
                                      }
                                      N_iter_and_L <-  fn_N_iter_and_L_of_a_ground_truth_timed_call(
                                            seconds_per_iteration_at_L  = short_timing$seconds_per_iteration,
                                            L                           = 1L,
                                            what                        = paste0(math_backend, ", N = ", N,
                                                                                 ", sampling ", n_chains, " x ",
                                                                                 threads_per_chain, " / ",
                                                                                 layout$num_chunks))
                                      N_iter_of_sampling_calls <-  N_iter_and_L$N_iter
                                      L_of_the_timed_call <-  N_iter_and_L$L
                                } else if (isTRUE(short_timing$seconds_per_iteration > 0) &&
                                           !is.finite(maximum_seconds_of_each_sampling_timed_call)) {
                                      N_iter_of_sampling_calls <-
                                            max(1, ceiling(target_seconds_of_timed_call /
                                                           short_timing$seconds_per_iteration))
                                }
                          }
                          n_timed_calls_sized_again <-  0
                          ## (the seconds of each call timed, by its iterations and L)
                          seconds_of_each_call_timed <-  numeric(0)
                          if (!timed_with_the_short_call_only) repeat {
                                timing <-  fn_time_sampling_of_Stan_model_for_each_layout(
                                                 # init_object                           = init_object,
                                                 init_object                           =
                                                       library_of_the_layout$init_object,
                                                 Stan_data_list                        = Stan_data_list,
                                                 # layouts                               = layout,
                                                 layouts                               = layout_given_to_the_library,
                                                 time_layout_in_one_call               = TRUE,
                                                 n_iterations_of_long_call             = N_iter_of_sampling_calls,
                                                 n_iterations_of_untimed_warm_up_call  = 0,
                                                 L_main                                = L_of_the_timed_call,
                                                 JSON_text_of_Stan_data_list           = JSON_text,
                                                 fn_snapshot_hardware_counters         =
                                                       fn_snapshot_hardware_counters,
                                                 initial_values_of_the_chains          =
                                                       initial_values_of_the_chains_of_each_N[[as.character(N)]],
                                                 nuisance_metric_of_the_timings        =
                                                       nuisance_metric_of_the_sampling_timings,
                                                 L_of_the_untimed_iterations           =
                                                       L_of_the_untimed_warm_up_iteration,
                                                 minimum_seconds_per_timing = 0,
                                                 n_iterations_of_short_call = 1,
                                                 eps_main = 1e-11,
                                                 pass_the_data_to_the_sampler_as_JSON_text_instead_of_a_file = FALSE)
                                ## (not a single divergent transition is allowed: one makes the timing invalid and
                                ##  stops the timings of this model)
                                if (!isTRUE(all(timing$n_divergent_transitions_of_timed_calls == 0))) {
                                      stop(paste0(math_backend, ", N = ", N, ", sampling ", n_chains, " x ",
                                                  threads_per_chain, ", ", layout$num_chunks, " chunks: ",
                                                  timing$n_divergent_transitions_of_timed_calls,
                                                  " divergent transition(s) in the timed calls."))
                                }
                                seconds_of_timed_call <-  timing$seconds_per_iteration * N_iter_of_sampling_calls
                                seconds_of_each_call_timed[paste0(N_iter_of_sampling_calls, " at L = ",
                                                                  L_of_the_timed_call)] <-  seconds_of_timed_call
                                ## (the seconds of the call with one iteration fewer, NA if not timed)
                                seconds_one_fewer <-  unname(seconds_of_each_call_timed[
                                      paste0(N_iter_of_sampling_calls - 1, " at L = ", L_of_the_timed_call)])
                                ## (the ground truth: the call is printed with its seconds, and one outside 0.5 to
                                ##  1 s stops everything; it is never timed again with other iterations)
                                if (is_the_ground_truth) {
                                      what_of_the_call <-  paste0(math_backend, ", N = ", N, ", sampling ",
                                                                  n_chains, " x ", threads_per_chain, " / ",
                                                                  layout$num_chunks, ", ",
                                                                  N_iter_of_sampling_calls, " iterations at L = ",
                                                                  L_of_the_timed_call)
                                      N_iter_and_L <-  fn_N_iter_and_L_of_a_ground_truth_call_outside_its_limits(
                                            seconds_of_the_call                = seconds_of_timed_call,
                                            seconds_per_iteration_of_the_call  = timing$seconds_per_iteration,
                                            L_of_the_call                      = L_of_the_timed_call,
                                            L_of_the_lp_grad_rule              = L_and_N_iter$L,
                                            n_times_sized_again                = n_timed_calls_sized_again,
                                            seconds_one_fewer                  = seconds_one_fewer,
                                            what                               = what_of_the_call)
                                      if (!is.null(N_iter_and_L)) {
                                            n_timed_calls_sized_again <-  n_timed_calls_sized_again + 1
                                            N_iter_of_sampling_calls <-  N_iter_and_L$N_iter
                                            L_of_the_timed_call <-  N_iter_and_L$L
                                            next
                                      }
                                      fn_stop_if_a_ground_truth_timed_call_lasted_too_long_or_too_short(
                                            seconds_of_the_call  = seconds_of_timed_call,
                                            N_iter_of_the_call   = N_iter_of_sampling_calls,
                                            L_of_the_call        = L_of_the_timed_call,
                                            seconds_one_fewer    = seconds_one_fewer,
                                            what                 = paste0(math_backend, ", N = ", N, ", sampling ",
                                                                          n_chains, " x ", threads_per_chain, " / ",
                                                                          layout$num_chunks, ", ",
                                                                          N_iter_of_sampling_calls, " iterations at L = ",
                                                                          L_of_the_timed_call))
                                      break
                                }
                                ## (a call too short for the chains' clock measures 0 s, e.g. one iteration of a
                                ##  model whose iteration lasts under a millisecond: the call is made 10 times
                                ##  longer and timed again, so that no number of iterations is divided by 0 s)
                                if (!isTRUE(seconds_of_timed_call > 0)) {
                                      N_iter_of_sampling_calls <-  10 * N_iter_of_sampling_calls
                                      next
                                }
                                if (seconds_of_timed_call > maximum_seconds_of_each_sampling_timed_call) {
                                      ## (one iteration is already longer than the most a timed call may last,
                                      ##  e.g. a layout with too few chunks at a large N: the layout is timed
                                      ##  again with fewer leapfrog steps, so that its call lasts about
                                      ##  target_seconds_of_timed_call; its seconds per iteration are scaled
                                      ##  back to L steps below, each step being one gradient)
                                      if (N_iter_of_sampling_calls == 1) {
                                            # if (L_of_the_timed_call == 1) {
                                            #       stop(paste0("One timed iteration at L = 1 exceeds ",
                                            #                   "maximum_seconds_of_each_sampling_timed_call; the ",
                                            #                   "measured call is retained in the run log."))
                                            # }
                                            ## (one iteration at L = 1 still lasts longer: that call is the
                                            ##  measurement of this layout, being longer than the call it
                                            ##  replaces, e.g. the unchunked layout at a large N)
                                            if (L_of_the_timed_call <= minimum_L) {
                                                  message(paste0("  ", n_chains, " x ", threads_per_chain, " / ",
                                                                 layout$num_chunks, ": one iteration at L = ", minimum_L, " ",
                                                                 "lasts ", formatC(seconds_of_timed_call,
                                                                                   format = "f", digits = 2),
                                                                 " s; that call is this layout's timing"))
                                                  break
                                            }
                                            L_of_the_timed_call <-  max(minimum_L, floor(L_of_the_timed_call *
                                                  target_seconds_of_timed_call / seconds_of_timed_call))
                                            next
                                      }
                                      N_iter_of_sampling_calls <-  max(1, floor(N_iter_of_sampling_calls *
                                            target_seconds_of_timed_call / seconds_of_timed_call))
                                      next
                                }
                                if (!isTRUE(seconds_of_timed_call < minimum_seconds_of_timed_call)) break
                                N_iter_of_sampling_calls <-  ceiling(1.1 * N_iter_of_sampling_calls *
                                                                     minimum_seconds_of_timed_call /
                                                                     seconds_of_timed_call)
                          }
                          NULL
                          }, error = function(e) conditionMessage(e))
                          if (!is.null(stop_of_the_layout)) {
                                stop(stop_of_the_layout)
                          }
                          ## (a layout timed with fewer leapfrog steps: its seconds per iteration and per draw
                          ##  scaled back to L steps, so that every layout of this N is compared at the same L)
                          timing$L_of_the_timed_call <-  L_of_the_timed_call
                          timing$seconds_of_the_timed_call <-  timing$seconds_per_iteration *
                                                               timing$n_iterations_of_long_call
                          ## (per LEAPFROG STEP only, every library alike: the timed call over its iterations times its
                          ##  own L, so no two rows can ever be compared at different L or iterations)
                          timing$seconds_per_leapfrog_step <-  timing$seconds_of_the_timed_call /
                                                               (timing$n_iterations_of_long_call * L_of_the_timed_call)
                          timing$seconds_per_iteration <-  timing$seconds_per_leapfrog_step
                          timing$seconds_per_draw_over_all_chains <-  timing$seconds_per_draw_over_all_chains / L_of_the_timed_call
                          timing$time_unit <-  "seconds per leapfrog step"
                          ## (the next layout's timed call: its iterations from this layout's measured speed,
                          ##  so that it lasts about target_seconds_of_timed_call and is rarely timed twice)
                          # N_iter_of_sampling_calls <-  max(1, ceiling(target_seconds_of_timed_call /
                          #                                             timing$seconds_per_iteration))
                          seconds_aimed_at_by_the_next_call <-  if (is_the_ground_truth)
                                                                      seconds_aimed_at_by_each_ground_truth_timed_call
                                                                else target_seconds_of_timed_call
                          ## (sized at this library's L from timing$seconds_per_leapfrog_step, as before the per-step unit)
                          N_iter_of_sampling_calls <-  max(1, round(seconds_aimed_at_by_the_next_call /
                                                                    (timing$seconds_per_leapfrog_step * L_and_N_iter$L)))
                          timing$phase <-  "sampling"
                          timing$timed_with_the_short_call_only <-  timed_with_the_short_call_only
                          timing$L_of_the_untimed_warm_up_iteration <-
                                L_of_the_untimed_warm_up_iteration_of_the_rows
                          timing$seconds_spent_on_the_short_call <-  seconds_spent_on_the_short_call
                          timing$seconds_per_draw_or_iteration_of_the_short_call <-
                                seconds_per_draw_or_iteration_of_the_short_call
                          if (!timed_with_the_short_call_only) {
                                fastest_seconds_per_draw_of_sampling_so_far <-
                                      min(fastest_seconds_per_draw_of_sampling_so_far,
                                          timing$seconds_per_draw_over_all_chains, na.rm = TRUE)
                          }
                          timing$TP_iter <-  1 / timing$seconds_per_draw_over_all_chains
                          timing$num_chunks_from_equations <-  num_chunks_from_equations
                          ## (the N_chunks asked for and, beside it, the chunk_size and the N_blocks that ran)
                          blocks_of_layout <-  fn_chunk_size_and_number_of_blocks_from_N_and_N_chunks(
                                                     N         = N,
                                                     N_chunks  = layout$num_chunks)
                          timing$chunk_size <-  blocks_of_layout$chunk_size
                          timing$N_blocks <-  blocks_of_layout$N_blocks
                          ## (an AUTO-CHUNKING library: its N_chunks_of_auto_chunking, the layout's num_chunks)
                          if (library_is_auto_chunked) timing$num_chunks_of_auto_chunking <-  layout$num_chunks
                          ## (which library ran the layout: the cell's stock library or its own)
                          timing <-  fn_rows_with_the_library_that_ran_the_layout(
                                           rows                   = timing,
                                           library_of_the_layout  = library_of_the_layout)
                          # timing$n_chunks_of_size_chunk_size <-  blocks_of_layout$n_chunks_of_size_chunk_size
                          timing$math_backend <-  math_backend
                          timing$N <-  N
                          timing$L <-  L_and_N_iter$L
                          timing$seconds_per_lp_grad_call <-  lp_grad$seconds_per_lp_grad_call
                          timing$M_bytes_per_chain <-  M_bytes
                          timing$relative_difference_of_the_log_density_vs_stock <-  relative_difference_of_the_log_density_vs_stock
                          timing$worst_relative_difference_of_every_derivative_vs_stock <-  worst_relative_difference_of_every_derivative_vs_stock
                          timing$passes_vs_stock <-  passes_vs_stock
                          timing <-  fn_write_rows(timing)
                          all_rows[[length(all_rows) + 1]] <-  timing
                          TP_iter_of_grid <-  c(TP_iter_of_grid, timing$TP_iter)
                          ## (the largest N_chunks is the fastest: twice it is timed too)
                          if (chunk_search_of_this_grid && (index_of_num_chunks == length(num_chunks_of_grid))) {
                                num_chunks_of_grid <-  fn_num_chunks_of_grid_with_the_next_count_of_the_chunk_search(
                                      num_chunks_of_grid               = num_chunks_of_grid,
                                      index_of_num_chunks              = index_of_num_chunks,
                                      TP_iter_of_grid                  = TP_iter_of_grid,
                                      first_counts_of_the_chunk_search = first_counts_of_the_chunk_search,
                                      all_rows                         = all_rows,
                                      N                                = N,
                                      threads_per_chain                = threads_per_chain)
                                ## (a halved count below the floor of the smaller N is never timed: the search ends there)
                                num_chunks_of_grid <-  num_chunks_of_grid[num_chunks_of_grid >= fewest_num_chunks_from_the_N_before]
## (no count limit, only time: a later pass that reuses the first pass's counts also doubles past its largest
##  count whilst it is within 10% of the fastest, until a count is at least 10% slower or the 5 minutes; it was
##  the first pass only)
} else if ((index_of_num_chunks == length(num_chunks_of_grid)) &&
                              # (which.max(TP_iter_of_grid) == length(TP_iter_of_grid)) &&
                              fn_the_largest_is_doubled_again(TP_iter_of_grid)) {
                                # if (ceiling(N / (2 * num_chunks_of_grid[index_of_num_chunks])) ==
                                #     ceiling(N / num_chunks_of_grid[index_of_num_chunks])) {
                                ## (twice the chunks would be more chunks than N: the doublings end here)
                                if ((!missing(most_num_chunks_of_grid)) &&
                                    (2 * num_chunks_of_grid[index_of_num_chunks] > most_num_chunks_of_grid)) {
                                      ## (the most chunks of the grid, e.g. 1 with no chunking at all:
                                      ##  the doublings end here, and the search is finished)
                                } else if (2 * num_chunks_of_grid[index_of_num_chunks] > N) {
                                      ## (at most N chunks: no count past this one exists, the doublings end
                                      ##  here, and the search is finished)
                                      # sampling_line_not_bracketed <-  TRUE
                                      # fn_write_unbracketed_line(N,
                                      #                           math_backend,
                                      #                           "sampling",
                                      #                           n_chains,
                                      #                           threads_per_chain,
                                      #                           num_chunks_of_grid[index_of_num_chunks])
                                } else {
                                      num_chunks_of_grid <-  c(num_chunks_of_grid,
                                                               2 * num_chunks_of_grid[index_of_num_chunks])
                                }
                          }
                          index_of_num_chunks <-  index_of_num_chunks + 1
                    }
                    ## (the counts this first pass timed, kept for the later passes of this library and N; a later pass
                    ##  whose search went on past them keeps its longer grid)
                    if (!counts_of_the_first_pass_reused ||
                        (length(num_chunks_of_grid) > length(setup_kept[[key_of_the_counts]]))) {
                          setup_store_now <-  setup_store
                          if (file.exists(file_of_the_setup_store)) setup_store_now <-  readRDS(file_of_the_setup_store)
                          setup_store_now[[key_of_the_setup]][[key_of_the_counts]] <-  num_chunks_of_grid
                          saveRDS(setup_store_now, paste0(file_of_the_setup_store, ".part"))
                          file.rename(paste0(file_of_the_setup_store, ".part"), file_of_the_setup_store)
                    }

              }
              ## (the sampling search of this N and math backend ran to its end: written to the file of finished
              ##  searches)
              if (("sampling" %in% phases_to_time) && !sampling_search_is_finished &&
                  !sampling_line_not_bracketed) {
                    fn_write_finished_search(N, math_backend, "sampling", n_chains_sampling)
              }
              ##
              ## ---- (5) the burn-in layouts (the persistent burn-in worker, one untimed iteration first):
              ##
              # for (threads_per_chain in threads_per_chain_of_burnin_layouts) {
              threads_per_chain_of_burnin_layouts_of_this_case <-  threads_per_chain_of_burnin_layouts
              if (burnin_search_is_finished) threads_per_chain_of_burnin_layouts_of_this_case <-  c()
              for (threads_per_chain in threads_per_chain_of_burnin_layouts_of_this_case) {

                    # equations <-  fn_compute_sampling_num_chunks_for_CPUs_of_this_process(
                    #                     M_bytes_per_chain       = M_bytes,
                    #                     n_chains_sampling       = n_chains_burnin,
                    #                     n_threads_WCP_sampling  = threads_per_chain,
                    #                     gradient_type           = "autodiff")
                    # num_chunks_from_equations <-  2^ceiling(log2(max(1, equations$N_chunks)))
                    num_chunks_from_equations <-  fn_burnin_num_chunks_of_Paper_1_equation_at_threads_per_chain(
                          M_bytes_per_chain             = M_bytes_of_the_equations,
                          N_units                       = N,
                          n_chains_burnin               = n_chains_burnin,
                          n_threads_WCP_burnin          = threads_per_chain,
                          kind_of_tape                  = kind_of_tape_of_this_library,
                          N_cores_available             = N_cores_of_the_equations,
                          L2_cache_size_bytes_per_core  = L2_cache_and_threads_per_core$L2_cache_size_bytes
                    )$num_chunks_burnin
                    fewest_num_chunks_from_the_N_before <-  fewest_num_chunks_of_burnin_from_the_N_before
                    ## (a search already started for these chains and threads: the equations' N_chunks saved with
                    ##  its rows, so that the grid, and hence the search's path, is the same as before it stopped)
                    rows_saved_of_these_threads <-  fn_saved_rows_of_layouts(rows_saved_of_the_case,
                                                                             "burnin",
                                                                             n_chains_burnin,
                                                                             threads_per_chain,
                                                                             NULL)
                    if (!is.null(rows_saved_of_these_threads) &&
                        is.finite(rows_saved_of_these_threads$num_chunks_from_equations[1])) {
                          num_chunks_from_equations <-  rows_saved_of_these_threads$num_chunks_from_equations[1]
                    }
                    # num_chunks_of_grid <-  fn_num_chunks_of_grid(threads_per_chain, num_chunks_from_equations,
                    #                                              most_num_chunks, N)
                    num_chunks_of_grid <-  fn_num_chunks_of_grid(threads_per_chain, N)
                    chunk_search_of_this_grid <-  chunk_search_from_the_equations &&
                                                  isTRUE(is.finite(num_chunks_from_equations))
                    if (chunk_search_of_this_grid) {
                          X <-  round(num_chunks_from_equations)
                          ## (never below the fastest count of the smaller N, Enzo 9 Dec 15:34; stock's one chunk aside)
                          if (isTRUE(most_num_chunks_of_the_chunk_search > 1)) X <-  max(X, fewest_num_chunks_from_the_N_before)
                          ## (an X above the most chunks N allows, e.g. 1110 at N 324, would leave the grid below empty and
                          ##  no layout saved: X is capped at the largest power of 2 not above that limit, so the search
                          ##  starts from the most chunks N allows; an X within the limit is left as it is)
                          limit_of_the_chunks <-  min(N, most_num_chunks_of_the_chunk_search)
                          if (is.finite(limit_of_the_chunks) && X > limit_of_the_chunks && limit_of_the_chunks >= 1) {
                                X <-  2^floor(log2(limit_of_the_chunks))
                          }
                          ## (X, the calculator's own count, is timed first, then X/2 and 2X on either side of it;
                          ##  the search then goes on from whichever of the three is fastest, in that one direction)
                          num_chunks_of_grid <-  c(X, floor(X / 2), 2 * X)
                          # num_chunks_of_grid <-  sort(unique(num_chunks_of_grid[
                          #       (num_chunks_of_grid >= max(1, threads_per_chain)) &
                          #       (num_chunks_of_grid <= min(N, most_num_chunks_of_the_chunk_search))]))
                          num_chunks_of_grid <-  unique(num_chunks_of_grid[
                                (num_chunks_of_grid >= max(1, threads_per_chain, fewest_num_chunks_from_the_N_before)) &
                                (num_chunks_of_grid <= min(N, most_num_chunks_of_the_chunk_search))])
                    }
                    ## (stock, most N_chunks 1: its one layout, whatever X is, e.g. X = 8 gives the grid 4, 8, 16, all
                    ##  above 1, so otherwise no layout runs and no row is saved)
                    if (isTRUE(most_num_chunks_of_the_chunk_search <= 1)) num_chunks_of_grid <-  1
                    ## (the first counts of the chunk search, X, X/2 and 2X as the bounds leave them, kept once here,
                    ##  before any count is appended to the grid: the search's direction is read from these alone, so
                    ##  a count appended after an X/2 or 2X dropped at the bounds is never taken for one of them)
                    first_counts_of_the_chunk_search <-  num_chunks_of_grid
                    ## (a later pass of this library and N: the counts its first pass timed in this grid, from the
                    ##  set-up store, each timed once more, with no search and no doubling; the grids of an N are
                    ##  numbered in the order they run, so the sampling grid and a burn-in grid are kept apart)
                    grid_number_of_this_N <-  grid_number_of_this_N + 1
                    key_of_the_counts <-  paste0("counts_of_grid_", grid_number_of_this_N, "_", n_chains, "_chains_x_",
                                                 threads_per_chain, "_threads")
                    # counts_of_the_first_pass_reused <-  !is.null(setup_kept[[key_of_the_counts]])
                    ## (a stored grid only when its first count is this pass's X: counts stored before the calculator
                    ##  changed never replace its X, e.g. SV at N 3975 searched from a stored 16 whilst X was 8)
                    counts_of_the_first_pass_reused <-  !is.null(setup_kept[[key_of_the_counts]]) &&
                                                        isTRUE(setup_kept[[key_of_the_counts]][1] == num_chunks_of_grid[1])
                    if (counts_of_the_first_pass_reused) {
                          # num_chunks_of_grid <-  setup_kept[[key_of_the_counts]]
                          ## (and never a stored count below the floor of the smaller N)
                          num_chunks_of_grid <-  setup_kept[[key_of_the_counts]][
                                setup_kept[[key_of_the_counts]] >= fewest_num_chunks_from_the_N_before]
                          ## (no limit on N_chunks, only the search's seconds: the first pass's counts are timed again,
                          ##  and the search goes on from them, so a fastest largest (or smallest) count is doubled (or
                          ##  halved) on, as on the first pass; its first counts are the stored grid's leading ones, X, X/2
                          ##  and 2X as the first pass kept them)
                          # chunk_search_of_this_grid <-  FALSE
                          first_counts_of_the_chunk_search <-  utils::head(num_chunks_of_grid,
                                                                           length(first_counts_of_the_chunk_search))
                          message(paste0("Stan, N = ", N, ", ", n_chains, " chains: the chunk counts of the first pass (",
                                         paste(num_chunks_of_grid, collapse = ", "), "), read from the set-up store, the search going on from them"))
                    }
                    ## (the check of the output against stock, once for each library and N, on its first pass: the log
                    ##  density and every derivative of the chunked library at the first count of the grid (the
                    ##  calculator's X), at the point of the lp_grad timing, against the stock library at the same point;
                    ##  log density 1e-6 and every derivative 1e-4, each relative to max(1, |stock|), as in
                    ##  R_fn_check_the_value_and_every_derivative_of_an_auto_chunked_library.R; on every row of the N)
                    ## (and at a first count of 1, when that one chunk runs on the auto-chunked library itself)
                    if (library_is_auto_chunked && (grid_number_of_this_N == 1) && is.null(setup_kept$check_vs_stock) &&
                        !is.null(lp_grad$gradient_of_the_first_call) &&
                        (isTRUE(num_chunks_of_grid[1] > 1) ||
                         (isTRUE(num_chunks_of_grid[1] == 1) &&
                          isFALSE(one_chunk_layouts_of_an_auto_chunked_library_timed_on_its_stock_library)))) {
                          stock_library_of_the_check <-  fn_stock_library_of_the_auto_chunked_cell(arguments_of_build = arguments_of_build)
                          if (is.na(stock_library_of_the_check$why_it_is_not_used)) {
                                fn_set_the_chunks_of_auto_chunking_of_the_library(init_object = init_object, N = N, N_chunks = num_chunks_of_grid[1])
                                JSON_text_of_the_check <-  sub(pattern = "^\\s*\\{",
                                                               replacement = paste0("{\"N_chunks_of_auto_chunking\": ", as.integer(num_chunks_of_grid[1]), ", "),
                                                               x = fn_JSON_text_of_Stan_data_list_with_the_chunks_of_N_chunks(JSON_text_of_Stan_data_list = JSON_text,
                                                                                                                              N = N,
                                                                                                                              N_chunks = num_chunks_of_grid[1]))
                                ## (stock's side of the check, kept once for the stock library and N: its point, log density
                                ##  and gradient; a chunked library built again is checked at that same point, stock never
                                ##  called again)
                                file_of_the_stock_reference <-  file.path(getwd(), paste0("store_of_the_stock_reference_of_E5_DEBUG_",
                                                                                         unname(tools::md5sum(stock_library_of_the_check$stock_so_file)),
                                                                                         "_N_", N, ".rds"))
                                stock_reference <-  NULL
                                if (file.exists(file_of_the_stock_reference)) stock_reference <-  readRDS(file_of_the_stock_reference)
                                ## (align parameter order between stock and chunked libraries by unconstrained parameter
                                ##  names via NicoStan's own reader, e.g. when _nuisance_first.stan reorders parameters {};
                                ##  stock_reference stays in stock order and stock is never re-run)
                                names_of_stock <-  callr::r(function(fn, so, json) fn(model_so_file = so, JSON_text_of_Stan_data = json, points = list())$unconstrained_parameter_names,
                                                            list(fn = NicoStan:::fn_log_density_and_gradient_of_compiled_Stan_model_at_points,
                                                                 so = stock_library_of_the_check$stock_so_file,
                                                                 json = JSON_text))
                                names_of_chunked <-  callr::r(function(fn, so, json) fn(model_so_file = so, JSON_text_of_Stan_data = json, points = list())$unconstrained_parameter_names,
                                                              list(fn = NicoStan:::fn_log_density_and_gradient_of_compiled_Stan_model_at_points,
                                                                   so = init_object$model_so_file,
                                                                   json = JSON_text_of_the_check))
                                order_of_stock_in_chunked <-  match(names_of_stock, names_of_chunked)
                                if ((length(names_of_stock) != length(names_of_chunked)) || anyNA(order_of_stock_in_chunked)) {
                                      stop(paste0("CHECK vs stock: unconstrained parameter names of stock (",
                                                  length(names_of_stock), ") and chunked (", length(names_of_chunked),
                                                  ") do not match (", sum(is.na(order_of_stock_in_chunked)), " missing)."))
                                }
                                if (!is.null(stock_reference)) {
                                      point_stock_of_the_check <-  stock_reference$point
                                      point_chunked_of_the_check <-  numeric(length(point_stock_of_the_check))
                                      point_chunked_of_the_check[order_of_stock_in_chunked] <-  point_stock_of_the_check
                                } else {
                                      point_chunked_of_the_check <-  lp_grad$point_of_the_first_call
                                      point_stock_of_the_check <-  point_chunked_of_the_check[order_of_stock_in_chunked]
                                }
                                chunked_of_the_check <-  fn_seconds_per_lp_grad_call_of_compiled_Stan_model(model_so_file = init_object$model_so_file,
                                                                                                           JSON_text_of_Stan_data = JSON_text_of_the_check,
                                                                                                           stop_if_library_already_loaded = FALSE,
                                                                                                           n_nuisance_owned_by_NicoStan = n_nuisance_owned_by_NicoStan,
                                                                                                           n_nuisance_of_a_regular_library = fn_n_nuisance_of_a_regular_library_of_auto_chunking_or_0(init_object = init_object),
                                                                                                           auto_chunking = TRUE,
                                                                                                           BridgeStan_model_already_built_from_the_same_JSON_text = NULL,
                                                                                                           fn_whether_the_repeated_calls_are_needed = function(seconds_per_lp_grad_call) FALSE,
                                                                                                           seconds_of_repeated_calls = 0.1,
                                                                                                           n_batches = 5,
                                                                                                           unconstrained_parameter_vector = point_chunked_of_the_check,
                                                                                                           propto = TRUE,
                                                                                                           jacobian = TRUE,
                                                                                                           seed = 123,
                                                                                                           measure_the_memory_of_one_gradient_in_this_R_process = FALSE)
                                fn_set_the_chunks_of_auto_chunking_of_the_library(init_object = init_object, N = N, N_chunks = 1)
                                stock_of_the_check <-  if (!is.null(stock_reference)) stock_reference else fn_seconds_per_lp_grad_call_of_compiled_Stan_model(model_so_file = stock_library_of_the_check$stock_so_file,
                                                                                                         JSON_text_of_Stan_data = JSON_text,
                                                                                                         stop_if_library_already_loaded = FALSE,
                                                                                                         n_nuisance_owned_by_NicoStan = n_nuisance_owned_by_NicoStan,
                                                                                                         n_nuisance_of_a_regular_library = 0,
                                                                                                         auto_chunking = FALSE,
                                                                                                         BridgeStan_model_already_built_from_the_same_JSON_text = NULL,
                                                                                                         fn_whether_the_repeated_calls_are_needed = function(seconds_per_lp_grad_call) FALSE,
                                                                                                         seconds_of_repeated_calls = 0.1,
                                                                                                         n_batches = 5,
                                                                                                         unconstrained_parameter_vector = point_stock_of_the_check,
                                                                                                         propto = TRUE,
                                                                                                         jacobian = TRUE,
                                                                                                         seed = 123,
                                                                                                         measure_the_memory_of_one_gradient_in_this_R_process = FALSE)
                                values_chunked <-  c(chunked_of_the_check$log_density, chunked_of_the_check$gradient_of_the_first_call[order_of_stock_in_chunked])
                                values_stock <-  c(stock_of_the_check$log_density, stock_of_the_check$gradient_of_the_first_call)
                                if (is.null(stock_reference)) {
                                      saveRDS(list(point = point_stock_of_the_check,
                                                   log_density = stock_of_the_check$log_density,
                                                   gradient_of_the_first_call = stock_of_the_check$gradient_of_the_first_call),
                                              paste0(file_of_the_stock_reference, ".part"))
                                      file.rename(paste0(file_of_the_stock_reference, ".part"), file_of_the_stock_reference)
                                }
                                if (length(values_chunked) == length(values_stock)) {
                                      relative_differences <-  abs(values_chunked - values_stock) / pmax(1, abs(values_stock))
                                      relative_difference_of_the_log_density_vs_stock <-  relative_differences[1]
                                      worst_relative_difference_of_every_derivative_vs_stock <-  max(c(0, relative_differences[-1]))
                                      passes_vs_stock <-  (relative_difference_of_the_log_density_vs_stock <= 1e-6) &&
                                                          (worst_relative_difference_of_every_derivative_vs_stock <= 1e-4)
                                }
                                message(paste0("CHECK vs stock, N = ", N, ", ", num_chunks_of_grid[1], " chunks: log density ",
                                               signif(relative_difference_of_the_log_density_vs_stock, 3), ", worst derivative ",
                                               signif(worst_relative_difference_of_every_derivative_vs_stock, 3), ": ",
                                               if (isTRUE(passes_vs_stock)) "PASS" else "FLAG"))
                                ## (the check's result kept with the set-up of this library and N, so every later pass
                                ##  fills its rows from it: no call made again, stock not run again)
                                setup_store_now <-  setup_store
                                if (file.exists(file_of_the_setup_store)) setup_store_now <-  readRDS(file_of_the_setup_store)
                                setup_store_now[[key_of_the_setup]]$check_vs_stock <-  list(relative_difference_of_the_log_density_vs_stock = relative_difference_of_the_log_density_vs_stock,
                                                                                            worst_relative_difference_of_every_derivative_vs_stock = worst_relative_difference_of_every_derivative_vs_stock,
                                                                                            passes_vs_stock = passes_vs_stock,
                                                                                            num_chunks = num_chunks_of_grid[1])
                                saveRDS(setup_store_now, paste0(file_of_the_setup_store, ".part"))
                                file.rename(paste0(file_of_the_setup_store, ".part"), file_of_the_setup_store)
                          }
                    } else if (library_is_auto_chunked && (grid_number_of_this_N == 1) && !is.null(setup_kept$check_vs_stock)) {
                          ## (a later pass: the first pass's check of this library and N, read from the set-up store)
                          relative_difference_of_the_log_density_vs_stock <-  setup_kept$check_vs_stock$relative_difference_of_the_log_density_vs_stock
                          worst_relative_difference_of_every_derivative_vs_stock <-  setup_kept$check_vs_stock$worst_relative_difference_of_every_derivative_vs_stock
                          passes_vs_stock <-  setup_kept$check_vs_stock$passes_vs_stock
                          message(paste0("CHECK vs stock, N = ", N, ", ", setup_kept$check_vs_stock$num_chunks, " chunks (read from the set-up store): ",
                                         if (isTRUE(passes_vs_stock)) "PASS" else "FLAG"))
                    }
                    TP_iter_of_grid <-  c()
                    index_of_num_chunks <-  1
                    while (index_of_num_chunks <= length(num_chunks_of_grid)) {
                          num_chunks <-  num_chunks_of_grid[index_of_num_chunks]
                          ## (a layout already timed by a full call and saved: its row is used, never timed again)
                          saved_rows_of_this_layout <-  fn_saved_rows_of_layouts(rows_saved_of_the_case,
                                                                                 "burnin",
                                                                                 n_chains_burnin,
                                                                                 threads_per_chain,
                                                                                 num_chunks)
                          if (!is.null(saved_rows_of_this_layout)) {
                                saved_row <-  saved_rows_of_this_layout[nrow(saved_rows_of_this_layout), ]
                                step_of_saved_row <-  if ("seconds_per_leapfrog_step" %in% names(saved_row)) saved_row$seconds_per_leapfrog_step else NA_real_
                                TP_iter_of_saved_row <-  if (isTRUE(step_of_saved_row > 0)) saved_row$n_chains / step_of_saved_row else NA_real_
                                ## (a saved row is per leapfrog step, as fn_write_rows writes every row: its seconds
                                ##  per iteration at this library's L, the unit of the burn-in seconds timed here, from
                                ##  seconds_per_leapfrog_step, as the sampling saved-row reader does)
                                # seconds_per_iteration_of_the_saved_row <-  if (isTRUE(saved_row$time_unit == "seconds per leapfrog step"))
                                #       saved_row$seconds_per_leapfrog_step * L_and_N_iter$L else saved_row$seconds_per_iteration
                                seconds_per_iteration_of_the_saved_row <-  step_of_saved_row * L_and_N_iter$L
                                message(paste0("  burn-in ", n_chains_burnin, " x ", threads_per_chain, " / ",
                                               num_chunks, ": already timed (saved at ", saved_row$saved_at,
                                               ", ", formatC(step_of_saved_row, format = "e",
                                                             digits = 4),
                                               " s per leapfrog step): not timed again"))
                                fastest_seconds_per_iteration_of_burnin_so_far <-
                                      min(fastest_seconds_per_iteration_of_burnin_so_far,
                                          seconds_per_iteration_of_the_saved_row, na.rm = TRUE)
                                if (isTRUE(seconds_per_iteration_of_the_saved_row > 0)) {
                                      N_iter_of_burnin_calls <-  max(1, round(
                                            seconds_aimed_at_by_the_call_after_a_saved_layout /
                                            seconds_per_iteration_of_the_saved_row))
                                }
                                all_rows[[length(all_rows) + 1]] <-  saved_row
                                # TP_iter_of_grid <-  c(TP_iter_of_grid, saved_row$TP_iter)
                                TP_iter_of_grid <-  c(TP_iter_of_grid, TP_iter_of_saved_row)
                                ## (the largest N_chunks is the fastest: twice it is timed too, as below)
                                if (chunk_search_of_this_grid && (index_of_num_chunks == length(num_chunks_of_grid))) {
                                      num_chunks_of_grid <-  fn_num_chunks_of_grid_with_the_next_count_of_the_chunk_search(
                                            num_chunks_of_grid               = num_chunks_of_grid,
                                            index_of_num_chunks              = index_of_num_chunks,
                                            TP_iter_of_grid                  = TP_iter_of_grid,
                                            first_counts_of_the_chunk_search = first_counts_of_the_chunk_search,
                                            all_rows                         = all_rows,
                                            N                                = N,
                                            threads_per_chain                = threads_per_chain)
                                ## (a halved count below the floor of the smaller N is never timed: the search ends there)
                                num_chunks_of_grid <-  num_chunks_of_grid[num_chunks_of_grid >= fewest_num_chunks_from_the_N_before]
## (no count limit, only time: a later pass that reuses the first pass's counts also doubles past its largest
##  count whilst it is within 10% of the fastest, until a count is at least 10% slower or the 5 minutes; it was
##  the first pass only)
} else if ((index_of_num_chunks == length(num_chunks_of_grid)) &&
                                    # (which.max(TP_iter_of_grid) == length(TP_iter_of_grid)) &&
                                    ##  of the fastest)
                                    fn_the_largest_is_doubled_again(TP_iter_of_grid)) {
                                      # if (ceiling(N / (2 * num_chunks)) == ceiling(N / num_chunks)) {
                                      ## (twice the chunks would be more chunks than N: the doublings end here)
                                      if ((!missing(most_num_chunks_of_grid)) &&
                                          (2 * num_chunks > most_num_chunks_of_grid)) {
                                            ## (the most chunks of the grid, e.g. 1 with no chunking at all:
                                            ##  the doublings end here, and the search is finished)
                                      } else if (2 * num_chunks > N) {
                                            ## (at most N chunks: no count past this one exists, the doublings
                                            ##  end here, and the search is finished)
                                            # burnin_line_not_bracketed <-  TRUE
                                            # fn_write_unbracketed_line(N,
                                            #                           math_backend,
                                            #                           "burnin",
                                            #                           n_chains_burnin,
                                            #                           threads_per_chain,
                                            #                           num_chunks)
                                      } else {
                                            num_chunks_of_grid <-  c(num_chunks_of_grid, 2 * num_chunks)
                                      }
                                }
                                index_of_num_chunks <-  index_of_num_chunks + 1
                                next
                          }
                          ##
                          ## ---- The layout's chunks: one count, of auto-chunking and of the model's reduce_sum ----------------------
                          ##
                          wall_start_of_the_layout <-  proc.time()[["elapsed"]]
                          ## (a library built with auto_chunking = TRUE is given the layout's num_chunks by
                          ##  nico_chunked_var_set() before each worker is built or run, and the model's
                          ##  reduce_sum, if it has one, takes the same num_chunks from the data: one shared
                          ##  count, never two)
                          num_chunks_of_the_models_reduce_sum <-  num_chunks
                          JSON_text_of_the_layout <-  JSON_text
                          ## (the library that runs this layout: the cell's stock library for a one-chunk layout of
                          ##  an AUTO-CHUNKING library, the cell's own library otherwise)
                          library_of_the_layout <-  fn_library_that_runs_the_layout(num_chunks = num_chunks)
                          ## (the layout's burn-in worker kept from its short call for its timed call(s): its data
                          ##  file, worker and untimed iteration once per layout, not once per call, about 0.075 s
                          ##  data file removed, without gc(), which costs about 0.1 s)
                          if (exists("workers_of_the_layout", inherits = FALSE)) {
                                for (name_of_kept_layout in ls(envir = workers_of_the_layout)) {
                                      kept_worker <-  workers_of_the_layout[[name_of_kept_layout]]
                                      path_of_kept_data <-  kept_worker$json_file_path
                                      if (is.character(path_of_kept_data) &&
                                          grepl("\\.json$", path_of_kept_data)) {
                                            unlink(path_of_kept_data)
                                      }
                                }
                                rm(list = ls(envir = workers_of_the_layout), envir = workers_of_the_layout)
                          }
                          workers_of_the_layout <-  list2env(list())
                          ## (the screening, as for the sampling layouts: by seconds per iteration)
                          timed_with_the_short_call_only <-  FALSE
                          seconds_spent_on_the_short_call <-  0
                          seconds_per_draw_or_iteration_of_the_short_call <-  NA_real_
                          ## (the leapfrog steps of this layout's burn-in call: L, fewer only in the ground truth
                          ##  when one iteration at L lasts longer than a ground-truth timed call may last)
                          L_of_the_burnin_call <-  L_and_N_iter$L
                          ## (the seconds of the timed call as measured, at its own L, before any scaling to L)
                          seconds_of_the_burnin_timed_call <-  NA_real_
                          ## (the short and timed calls of this layout; a stop in them is kept, and handled below)
                          stop_of_the_layout <-  tryCatch({
                          # if (screening_is_on && (num_chunks > 1) &&
                          #     is.finite(fastest_seconds_per_iteration_of_burnin_so_far)) {
                          if (screening_is_on &&
                              (is_the_ground_truth || ((num_chunks > 1) &&
                                                       is.finite(fastest_seconds_per_iteration_of_burnin_so_far)))) {
                                # N_iter_of_the_short_call <-  max(1, floor(N_iter_of_burnin_calls *
                                                                          # seconds_of_short_call /
                                                                          # target_seconds_of_timed_call))
                                N_iter_of_the_short_call <-  if (is_the_ground_truth) 1 else
                                                                  max(1, floor(N_iter_of_burnin_calls *
                                                                               seconds_of_short_call /
                                                                               target_seconds_of_timed_call))
                                ## (the ground truth's short call: one leapfrog step of every chain at full load)
                                L_of_the_short_call <-  if (is_the_ground_truth) 1L else L_and_N_iter$L
                                snapshot_before <-  fn_snapshot_or_NA()
                                seconds_spent_on_the_short_call <-  system.time({
                                burnin_timing <-  fn_time_burnin_iteration_for_each_num_chunks(
                                      # init_object                         = init_object,
                                      init_object                         = library_of_the_layout$init_object,
                                      Stan_data_list                      = Stan_data_list,
                                      n_chains_burnin                     = n_chains_burnin,
                                      n_threads_WCP_burnin                = threads_per_chain,
                                      num_chunks_candidates               = num_chunks_of_the_models_reduce_sum,
                                      n_rounds                            = 1,
                                      environment_of_workers_kept_for_reuse  = workers_of_the_layout,
                                      n_timed_iterations                  = N_iter_of_the_short_call,
                                      minimum_seconds_per_timing          = 0,
                                      L_main                              = L_of_the_short_call,
                                      JSON_text_of_Stan_data_list         = JSON_text_of_the_layout,
                                      ## (the data given as its JSON text, with the layout's chunk_size: no data
                                      ##  file per call, and the worker takes the Stan model kept for that text,
                                      pass_the_data_to_the_worker_as_JSON_text_instead_of_a_file  = TRUE,
##                                      n_untimed_iterations_before_timing  = 1,
                                      n_untimed_iterations_before_timing  = 0,
                                      initial_values_of_the_chains        =
                                            initial_values_of_the_chains_of_each_N[[as.character(N)]],
                                      L_of_the_untimed_iterations_before_timing  =
                                            L_of_the_untimed_warm_up_iteration)
                                })[["elapsed"]]
                                snapshot_after <-  fn_snapshot_or_NA()
                                n_divergent_transitions_of_burnin_calls <-
                                      burnin_timing$n_divergent_transitions_of_timed_iterations[1]
                                n_transitions_of_burnin_calls <-
                                      burnin_timing$n_transitions_of_timed_iterations[1]
                                if (!isTRUE(n_divergent_transitions_of_burnin_calls == 0)) {
                                      stop(paste0(math_backend, ", N = ", N, ", burn-in ", n_chains_burnin, " x ",
                                                  threads_per_chain, ", ", num_chunks, " chunks: ",
                                                  n_divergent_transitions_of_burnin_calls,
                                                  " divergent transition(s) in the short call."))
                                }
                                seconds_per_iteration_of_the_short_call <-
                                      burnin_timing$median_seconds_per_burnin_iteration[1]
                                seconds_per_draw_or_iteration_of_the_short_call <-
                                      seconds_per_iteration_of_the_short_call
                                message(paste0("  burn-in ", n_chains_burnin, " x ", threads_per_chain, " / ",
                                               num_chunks, ", short call: ",
                                               formatC(seconds_per_iteration_of_the_short_call *
                                                       N_iter_of_the_short_call, format = "f", digits = 2), " s"))
                                ## (the short call's seconds at L steps, as the fastest calls so far are kept)
                                seconds_per_iteration_of_the_short_call_at_L <-
                                      seconds_per_iteration_of_the_short_call * L_and_N_iter$L /
                                      L_of_the_short_call
                                if ((num_chunks > 1) &&
                                    isTRUE(seconds_per_iteration_of_the_short_call_at_L >
                                           most_ratio_to_the_fastest_for_the_full_call *
                                           fastest_seconds_per_iteration_of_burnin_so_far)) {
                                      timed_with_the_short_call_only <-  TRUE
                                      seconds_per_iteration <-  seconds_per_iteration_of_the_short_call_at_L
                                      wall_seconds <-  seconds_spent_on_the_short_call
                                      N_iter_of_burnin_calls <-  N_iter_of_the_short_call
                                      L_of_the_burnin_call <-  L_of_the_short_call
                                      seconds_of_the_burnin_timed_call <-
                                            seconds_per_iteration_of_the_short_call * N_iter_of_the_short_call
                                } else if (is_the_ground_truth) {
                                      N_iter_and_L <-  fn_N_iter_and_L_of_a_ground_truth_timed_call(
                                            seconds_per_iteration_at_L  = seconds_per_iteration_of_the_short_call,
                                            L                           = 1L,
                                            what                        = paste0(math_backend, ", N = ", N,
                                                                                 ", burn-in ", n_chains_burnin, " x ",
                                                                                 threads_per_chain, " / ", num_chunks))
                                      N_iter_of_burnin_calls <-  N_iter_and_L$N_iter
                                      L_of_the_burnin_call <-  N_iter_and_L$L
                                } else if (isTRUE(seconds_per_iteration_of_the_short_call > 0)) {
                                      N_iter_of_burnin_calls <-
                                            max(1, ceiling(target_seconds_of_timed_call /
                                                           seconds_per_iteration_of_the_short_call))
                                }
                          }
                          n_timed_calls_sized_again <-  0
                          ## (the seconds of each call timed, by its iterations and L)
                          seconds_of_each_call_timed <-  numeric(0)
                          if (!timed_with_the_short_call_only) repeat {
                          snapshot_before <-  fn_snapshot_or_NA()
                          wall_seconds <-  system.time(
                                burnin_timing <-  fn_time_burnin_iteration_for_each_num_chunks(
                                                        # init_object                         = init_object,
                                                        init_object                         =
                                                              library_of_the_layout$init_object,
                                                        Stan_data_list                      = Stan_data_list,
                                                        n_chains_burnin                     = n_chains_burnin,
                                                        n_threads_WCP_burnin                = threads_per_chain,
                                                        num_chunks_candidates               =
                                                              num_chunks_of_the_models_reduce_sum,
                                                        n_rounds                            = 1,
                                                        environment_of_workers_kept_for_reuse  =
                                                              workers_of_the_layout,
                                                        n_timed_iterations                  =
                                                              N_iter_of_burnin_calls,
                                                        minimum_seconds_per_timing          = 0,
                                                        # L_main                              = L_and_N_iter$L,
                                                        L_main                              = L_of_the_burnin_call,
                                                        JSON_text_of_Stan_data_list         = JSON_text_of_the_layout,
                                                  pass_the_data_to_the_worker_as_JSON_text_instead_of_a_file =
                                                              TRUE,
##                                                        n_untimed_iterations_before_timing  = 1,
                                                        n_untimed_iterations_before_timing  = 0,
                                                        initial_values_of_the_chains        =
                                                              initial_values_of_the_chains_of_each_N[[
                                                                    as.character(N)]],
                                                        L_of_the_untimed_iterations_before_timing  =
                                                              L_of_the_untimed_warm_up_iteration)
                          )[["elapsed"]]
                          snapshot_after <-  fn_snapshot_or_NA()
                          ## (not a single divergent transition is allowed: the burn-in timing stops at the first,
                          ##  in its untimed and its timed iterations; its count of them is saved in every row)
                          n_divergent_transitions_of_burnin_calls <-
                                burnin_timing$n_divergent_transitions_of_timed_iterations[1]
                          n_transitions_of_burnin_calls <-  burnin_timing$n_transitions_of_timed_iterations[1]
                          if (!isTRUE(n_divergent_transitions_of_burnin_calls == 0)) {
                                stop(paste0(math_backend, ", N = ", N, ", burn-in ", n_chains_burnin, " x ",
                                            threads_per_chain, ", ", num_chunks, " chunks: ",
                                            n_divergent_transitions_of_burnin_calls,
                                            " divergent transition(s) in the timed calls."))
                          }
                          seconds_per_iteration <-  burnin_timing$median_seconds_per_burnin_iteration[1]
                          seconds_of_timed_call <-  seconds_per_iteration * N_iter_of_burnin_calls
                          seconds_of_the_burnin_timed_call <-  seconds_of_timed_call
                          seconds_of_each_call_timed[paste0(N_iter_of_burnin_calls, " at L = ",
                                                            L_of_the_burnin_call)] <-  seconds_of_timed_call
                          ## (the seconds of the call with one iteration fewer, NA if not timed)
                          seconds_one_fewer <-  unname(seconds_of_each_call_timed[
                                paste0(N_iter_of_burnin_calls - 1, " at L = ", L_of_the_burnin_call)])
                          ## (the ground truth: the call is printed with its seconds, one outside 0.5 to 1 s stops
                          ##  everything; a call with fewer leapfrog steps is scaled back to L steps)
                          if (is_the_ground_truth) {
                                what_of_the_call <-  paste0(math_backend, ", N = ", N, ", burn-in ",
                                                            n_chains_burnin, " x ", threads_per_chain, " / ",
                                                            num_chunks, ", ",
                                                            N_iter_of_burnin_calls, " iterations at L = ",
                                                            L_of_the_burnin_call)
                                N_iter_and_L <-  fn_N_iter_and_L_of_a_ground_truth_call_outside_its_limits(
                                      seconds_of_the_call                = seconds_of_timed_call,
                                      seconds_per_iteration_of_the_call  = seconds_per_iteration,
                                      L_of_the_call                      = L_of_the_burnin_call,
                                      L_of_the_lp_grad_rule              = L_and_N_iter$L,
                                      n_times_sized_again                = n_timed_calls_sized_again,
                                      seconds_one_fewer                  = seconds_one_fewer,
                                      what                               = what_of_the_call)
                                if (!is.null(N_iter_and_L)) {
                                      n_timed_calls_sized_again <-  n_timed_calls_sized_again + 1
                                      N_iter_of_burnin_calls <-  N_iter_and_L$N_iter
                                      L_of_the_burnin_call <-  N_iter_and_L$L
                                      next
                                }
                                fn_stop_if_a_ground_truth_timed_call_lasted_too_long_or_too_short(
                                      seconds_of_the_call  = seconds_of_timed_call,
                                      N_iter_of_the_call   = N_iter_of_burnin_calls,
                                      L_of_the_call        = L_of_the_burnin_call,
                                      seconds_one_fewer    = seconds_one_fewer,
                                      what                 = paste0(math_backend, ", N = ", N, ", burn-in ",
                                                                    n_chains_burnin, " x ", threads_per_chain, " / ",
                                                                    num_chunks, ", ", N_iter_of_burnin_calls,
                                                                    " iterations at L = ", L_of_the_burnin_call))
                                seconds_per_iteration <-  seconds_per_iteration * L_and_N_iter$L / L_of_the_burnin_call
                                break
                          }
                          if (!isTRUE(seconds_of_timed_call < minimum_seconds_of_timed_call)) break
                          N_iter_of_burnin_calls <-  ceiling(1.1 * N_iter_of_burnin_calls *
                                                             minimum_seconds_of_timed_call /
                                                             seconds_of_timed_call)
                          }
                          NULL
                          }, error = function(e) conditionMessage(e))
                          if (!is.null(stop_of_the_layout)) {
                                stop(stop_of_the_layout)
                          }
                          timing <-  data.frame( phase                               = "burnin",
                                                 n_chains                            = n_chains_burnin,
                                                 n_threads_WCP                       = threads_per_chain,
                                                 num_chunks                          = num_chunks,
                                                 seconds_per_iteration               = seconds_per_iteration,
                                                 seconds_per_draw_over_all_chains    = seconds_per_iteration /
                                                                                       n_chains_burnin,
                                                 TP_iter                             = n_chains_burnin /
                                                                                       seconds_per_iteration,
                                                 n_iterations_of_long_call           = N_iter_of_burnin_calls,
                                                 seconds_spent_timing                = wall_seconds,
                                                 n_divergent_transitions_of_timed_calls =
                                                       n_divergent_transitions_of_burnin_calls,
                                                 n_transitions_of_timed_calls        =
                                                       n_transitions_of_burnin_calls,
                                                 counter_snapshot_before_long_call   = snapshot_before,
                                                 counter_snapshot_after_long_call    = snapshot_after,
                                                 num_chunks_from_equations           = num_chunks_from_equations,
                                                 math_backend                        = math_backend,
                                                 N                                   = N,
                                                 L                                   = L_and_N_iter$L,
                                                 seconds_per_lp_grad_call            =
                                                       lp_grad$seconds_per_lp_grad_call,
                                                 M_bytes_per_chain                   = M_bytes,
                                                 timed_with_the_short_call_only      =
                                                       timed_with_the_short_call_only,
                                                 L_of_the_untimed_warm_up_iteration  =
                                                       L_of_the_untimed_warm_up_iteration_of_the_rows,
                                                 seconds_spent_on_the_short_call     =
                                                       seconds_spent_on_the_short_call,
                                                 seconds_per_draw_or_iteration_of_the_short_call =
                                                       seconds_per_draw_or_iteration_of_the_short_call,
                                                 L_of_the_timed_call                 = L_of_the_burnin_call,
                                                 seconds_of_the_timed_call           =
                                                       seconds_of_the_burnin_timed_call,
                                                 stringsAsFactors                    = FALSE)
                          ## (the N_chunks asked for and, beside it, the chunk_size and the N_blocks that ran)
                          blocks_of_layout <-  fn_chunk_size_and_number_of_blocks_from_N_and_N_chunks(
                                                     N         = N,
                                                     N_chunks  = num_chunks)
                          timing$chunk_size <-  blocks_of_layout$chunk_size
                          timing$N_blocks <-  blocks_of_layout$N_blocks
                          ## (an AUTO-CHUNKING library: its N_chunks_of_auto_chunking, the layout's num_chunks)
                          if (library_is_auto_chunked) timing$num_chunks_of_auto_chunking <-  num_chunks
                          ## (which library ran the layout: the cell's stock library or its own)
                          timing <-  fn_rows_with_the_library_that_ran_the_layout(
                                           rows                   = timing,
                                           library_of_the_layout  = library_of_the_layout)
                          # timing$n_chunks_of_size_chunk_size <-  blocks_of_layout$n_chunks_of_size_chunk_size
                          if (!timed_with_the_short_call_only) {
                                fastest_seconds_per_iteration_of_burnin_so_far <-
                                      min(fastest_seconds_per_iteration_of_burnin_so_far, seconds_per_iteration,
                                          na.rm = TRUE)
                          }
                          timing <-  fn_write_rows(timing)
                          all_rows[[length(all_rows) + 1]] <-  timing
                          ## (the next layout's timed call: its iterations from this layout's measured speed)
                          # N_iter_of_burnin_calls <-  max(1, ceiling(target_seconds_of_timed_call /
                          #                                           seconds_per_iteration))
                          ## (never divided by 0 s: a layout whose timing measured 0 s gives the next one 10
                          ##  times its iterations)
                          # N_iter_of_burnin_calls <-  if (isTRUE(seconds_per_iteration > 0)) {
                          #                                  max(1, ceiling(target_seconds_of_timed_call /
                          #                                                 seconds_per_iteration))
                          #                            } else 10 * N_iter_of_burnin_calls
                          ## (the ground truth aims at the middle of its 0.5 to 1 s window)
                          seconds_aimed_at_by_the_next_call <-  if (is_the_ground_truth)
                                                                      seconds_aimed_at_by_each_ground_truth_timed_call
                                                                else target_seconds_of_timed_call
                          N_iter_of_burnin_calls <-  if (isTRUE(seconds_per_iteration > 0)) {
                                                           max(1, round(seconds_aimed_at_by_the_next_call /
                                                                        seconds_per_iteration))
                                                     } else 10 * N_iter_of_burnin_calls
                          TP_iter_of_grid <-  c(TP_iter_of_grid, timing$TP_iter)
                          if (chunk_search_of_this_grid && (index_of_num_chunks == length(num_chunks_of_grid))) {
                                num_chunks_of_grid <-  fn_num_chunks_of_grid_with_the_next_count_of_the_chunk_search(
                                      num_chunks_of_grid               = num_chunks_of_grid,
                                      index_of_num_chunks              = index_of_num_chunks,
                                      TP_iter_of_grid                  = TP_iter_of_grid,
                                      first_counts_of_the_chunk_search = first_counts_of_the_chunk_search,
                                      all_rows                         = all_rows,
                                      N                                = N,
                                      threads_per_chain                = threads_per_chain)
                                ## (a halved count below the floor of the smaller N is never timed: the search ends there)
                                num_chunks_of_grid <-  num_chunks_of_grid[num_chunks_of_grid >= fewest_num_chunks_from_the_N_before]
## (no count limit, only time: a later pass that reuses the first pass's counts also doubles past its largest
##  count whilst it is within 10% of the fastest, until a count is at least 10% slower or the 5 minutes; it was
##  the first pass only)
} else if ((index_of_num_chunks == length(num_chunks_of_grid)) &&
                              # (which.max(TP_iter_of_grid) == length(TP_iter_of_grid)) &&
                              fn_the_largest_is_doubled_again(TP_iter_of_grid)) {
                                # if (ceiling(N / (2 * num_chunks)) == ceiling(N / num_chunks)) {
                                ## (twice the chunks would be more chunks than N: the doublings end here)
                                if ((!missing(most_num_chunks_of_grid)) &&
                                    (2 * num_chunks > most_num_chunks_of_grid)) {
                                      ## (the most chunks of the grid, e.g. 1 with no chunking at all:
                                      ##  the doublings end here, and the search is finished)
                                } else if (2 * num_chunks > N) {
                                      ## (at most N chunks: no count past this one exists, the doublings end
                                      ##  here, and the search is finished)
                                      # burnin_line_not_bracketed <-  TRUE
                                      # fn_write_unbracketed_line(N,
                                      #                           math_backend,
                                      #                           "burnin",
                                      #                           n_chains_burnin,
                                      #                           threads_per_chain,
                                      #                           num_chunks)
                                } else {
                                      num_chunks_of_grid <-  c(num_chunks_of_grid, 2 * num_chunks)
                                }
                          }
                          index_of_num_chunks <-  index_of_num_chunks + 1
                    }

              }
              ## (the burn-in search of this N, math backend and number of chains ran to its end: written to the
              ##  file of finished searches)
              if (("burnin" %in% phases_to_time) && !burnin_search_is_finished &&
                  !burnin_line_not_bracketed) {
                    fn_write_finished_search(N, math_backend, "burnin", n_chains_burnin)
              }

          }
        }
        ##
        return(value_not_printed <- all_rows)

}





















