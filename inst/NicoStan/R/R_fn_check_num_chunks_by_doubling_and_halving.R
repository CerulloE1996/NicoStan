##
##
#### ---- Paper 1's chunk check of N_chunks, for $sample() and BayesMVP: the one chunk search ---------------------
##
#' Paper 1's chunk check of N_chunks, for $sample() and BayesMVP: the one chunk search
#'
#' The chunk check of NicoStan's $sample() (fn_compute_sampling_num_chunks_for_Stan_model()) and of BayesMVP, by the
#' one chunk search of NicoStan, BayesMVP and their runners (fn_next_num_chunks_of_the_chunk_search()): from the
#' equations' N_chunks X (as given, at least fewest_num_chunks), X/2, X and 2X are timed in the same rounds; X the
#' fastest ends the check; X/2 or 2X the fastest goes on in that ONE direction, one count after another, and the
#' check ends once it is slower twice in a row (two counts past the fastest); the fastest timed is returned.
#'
#' @param num_chunks_start N_chunks from Paper 1's equations.
#' @param fn_median_seconds_per_iteration_of_each_num_chunks A function of a vector of chunk counts which times
#'   them, in the same rounds, and returns the median seconds per iteration of each, in the same order.
#' @param fewest_num_chunks The fewest chunks allowed (with WCP, N_threads/chain: at least one chunk per thread).
#' @param most_num_chunks The most chunks allowed (the N of the data for a model with its own chunk data).
#' @param multiple_of_num_chunks,powers_of_two,fraction_within_which_a_doubling_is_a_tie_and_the_doubling_after_it_is_timed
#'   Settings of the check this function made before the one chunk search; still given by its callers, not used.
#' @return A list: num_chunks (the fastest value timed), num_chunks_start (X), timings (a data frame: num_chunks
#'   and median_seconds_per_iteration of every chunk count timed) and n_timings (the number of chunk counts timed).
#' @export
fn_check_num_chunks_by_doubling_and_halving <-  function( num_chunks_start,
                                                          fn_median_seconds_per_iteration_of_each_num_chunks,
                                                          fewest_num_chunks,
                                                          most_num_chunks,
                                                          multiple_of_num_chunks,
                                                          powers_of_two,
                                fraction_within_which_a_doubling_is_a_tie_and_the_doubling_after_it_is_timed
) {

        ##
        ## ---- X (the equations' N_chunks as given, at least fewest_num_chunks) and X/2, X and 2X within
        ##      [fewest_num_chunks, most_num_chunks] (most_num_chunks is the N of the data: exactly N_chunks chunks
        ##      run, so that more chunks than units would leave chunks empty), timed in the same rounds:
        ##
        X <-  max(fewest_num_chunks, num_chunks_start)
        if (X > most_num_chunks) {
              stop(paste0("fn_check_num_chunks_by_doubling_and_halving: the starting N_chunks = ", X,
                          " is larger than most_num_chunks = ", most_num_chunks, " (the N of the data)."))
        }
        first_num_chunks <-  sort(unique(c(floor(X / 2), X, 2 * X)))
        first_num_chunks <-  first_num_chunks[(first_num_chunks >= fewest_num_chunks) &
                                              (first_num_chunks <= most_num_chunks)]
        num_chunks_timed <-  first_num_chunks
        seconds_timed <-  fn_median_seconds_per_iteration_of_each_num_chunks(num_chunks_timed)
        ##
        ## ---- then one count after another from the one chunk search, until it ends:
        ##
        search_goes_on <-  TRUE
        while (search_goes_on) {

              next_count <-  fn_next_num_chunks_of_the_chunk_search(
                                   num_chunks_timed                  = num_chunks_timed,
                                   seconds_of_each_num_chunks_timed  = seconds_timed,
                                   first_num_chunks                  = first_num_chunks,
                                   fewest_num_chunks                 = fewest_num_chunks,
                                   most_num_chunks                   = most_num_chunks)
              search_goes_on <-  !is.na(next_count)
              if (search_goes_on) {
                    num_chunks_timed <-  c(num_chunks_timed, next_count)
                    seconds_timed <-  c(seconds_timed, fn_median_seconds_per_iteration_of_each_num_chunks(next_count))
              }

        }
        timings <-  data.frame( num_chunks                    = num_chunks_timed,
                                median_seconds_per_iteration  = seconds_timed)
        timings <-  timings[order(timings$num_chunks), , drop = FALSE]
        rownames(timings) <-  NULL
        return(list( num_chunks        = num_chunks_timed[which.min(seconds_timed)],
                     num_chunks_start  = X,
                     timings           = timings,
                     n_timings         = length(num_chunks_timed)))
##
}

##
##
#### ---- the leapfrog steps per timed iteration, so that every timing lasts about the same time -----------------
##
#' Leapfrog steps per timed iteration, so that each timing of a model lasts about minimum_seconds_per_timing
#'
#' Times one iteration of one leapfrog step (after one untimed iteration) with the given layout, i.e. about one
#' gradient per chain, and returns the leapfrog steps per iteration with which n_timed_iterations iterations take
#' about minimum_seconds_per_timing: most_leapfrog_steps (20, as in Paper 1's burn-in benchmark) for a fast model,
#' fewer for a slow one (at least 1). With these steps, every timing of every model, N and math backend lasts
#' about minimum_seconds_per_timing (a fast model runs more iterations, see
#' [fn_time_burnin_iteration_for_each_num_chunks()]), rather than many seconds for a slow model.
#'
#' @param init_object,Stan_data_list,n_chains,n_threads_WCP,num_chunks The model and the layout timed.
#' @param n_timed_iterations,minimum_seconds_per_timing The timings these steps are for.
#' @param most_leapfrog_steps The most leapfrog steps per iteration (default 20).
#' @return The leapfrog steps per timed iteration (a whole number from 1 to most_leapfrog_steps).
#' @export
fn_leapfrog_steps_per_timed_iteration_for_timings_of_at_least_minimum_seconds <-  function(
        init_object,
        Stan_data_list,
        n_chains,
        n_threads_WCP,
        num_chunks,
        n_timed_iterations,
        minimum_seconds_per_timing,
        most_leapfrog_steps
) {

        ##
        seconds_per_one_step_iteration <-  fn_time_burnin_iteration_for_each_num_chunks( init_object                 = init_object,
                                                                                         Stan_data_list              = Stan_data_list,
                                                                                         n_chains_burnin             = n_chains,
                                                                                         n_threads_WCP_burnin        = n_threads_WCP,
                                                                                         num_chunks_candidates       = num_chunks,
                                                                                         n_rounds                    = 1,
                                                                                         n_timed_iterations          = 1,
                                                                                         minimum_seconds_per_timing  = 0,
                                                                                         L_main                      = 1,
                                                                                         eps_main = 1e-5,
                                                                                         environment_of_workers_kept_for_reuse = NULL,
                                                                                         JSON_text_of_Stan_data_list = NULL,
                                                                                         snapshot_hardware_counters_around_timed_iterations = FALSE,
                                                                                         n_untimed_iterations_before_timing = 0,
                                                                                         initial_values_of_the_chains = NULL,
                                                                                         main_sized_outputs_only_as_in_the_resident_burn_in = TRUE,
                                                                                         pass_the_data_to_the_worker_as_JSON_text_instead_of_a_file = FALSE,
                                                                                         L_of_the_untimed_iterations_before_timing = NULL)$median_seconds_per_burnin_iteration[1]
        leapfrog_steps <-  floor(minimum_seconds_per_timing /
                                 (n_timed_iterations * seconds_per_one_step_iteration))
        return(max(1, min(most_leapfrog_steps, leapfrog_steps)))
##
}






















