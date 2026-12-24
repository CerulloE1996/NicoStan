## Regression for the public summary getter. No sampling or recomputation of R-hat.
## Exercise the NicoStan source in checkout tests, and the namespace when installed.
if (file.exists(file.path("..", "R", "R_R6_class_bbb_plot_and_diagnose.R"))) {
    source(file.path("..", "R", "R_R6_class_bbb_plot_and_diagnose.R"))
    source(file.path("..", "R", "R_fn_create_superchain_ids.R"))
} else {
    MVP_plot_and_diagnose <- NicoStan::MVP_plot_and_diagnose
    fn_prepare_nested_rhat_grouping <- NicoStan:::fn_prepare_nested_rhat_grouping
}

## Metadata fixtures, not sampler settings. Use the p13ow log's four groups of four
## (APMS 100-row pilot, 24 Dec, line 531), deliberately interleaved so reconstructing
## consecutive blocks from the chain counts would fail this test.
ids <- rep(seq_len(4L), times = 4L)
record <- fn_prepare_nested_rhat_grouping(superchain_ids = ids,
                                          common_initial_states = TRUE,
                                          source = "getter_regression_fixture")
info <- list(n_chains_sampling = length(ids), n_superchains = record$n_superchains,
             nested_rhat_grouping_note = "not a recorded grouping")
obj <- MVP_plot_and_diagnose$new(model_summary = list(summaries = list(HMC_info = info)),
                                 init_object = NULL, n_nuisance = NULL, main_trace = NULL)
legacy <- obj$get_HMC_info()
stopifnot("nested_rhat_grouping" %in% names(legacy), is.null(legacy[["nested_rhat_grouping"]]))
for (item in list(record, list(status = "unavailable_initial_state_mapping_not_recorded"),
                  fn_prepare_nested_rhat_grouping(superchain_ids = ids[-1L],
                                                  common_initial_states = FALSE,
                                                  source = "getter_regression_fixture"))) {
    n_recorded <- if (is.null(item$superchain_ids)) length(ids) else length(item$superchain_ids)
    obj$summary_object$summaries$HMC_info$n_chains_sampling <- n_recorded
    obj$summary_object$summaries$HMC_info$nested_rhat_grouping <- item
    returned <- obj$get_HMC_info()
    stopifnot(identical(returned[["nested_rhat_grouping"]], item),
              identical(returned$n_superchains, info$n_superchains),
              identical(returned$n_chains_sampling, n_recorded),
              identical(names(returned), names(legacy)))
}
