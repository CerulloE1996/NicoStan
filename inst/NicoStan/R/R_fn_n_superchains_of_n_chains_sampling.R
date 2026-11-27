




#### ---- the superchains of a number of sampling chains (the rule of $sample()) ---------------------------------

#' The superchains of a number of sampling chains, by the rule of $sample() when n_superchains is not given
#'
#' The same rule as $sample() applies to the n_chains_sampling given or defaulted: n_chains_sampling superchains
#' below 16 chains, half for 16 to 31, a quarter for 32 to 63, an eighth for 64 to 127, and a sixteenth above 127.
#' Used when Paper 1's check of the sampling layout changes the sampling chains.
#'
#' @param n_chains_sampling The sampling chains.
#' @return The superchains (an integer).
#' @keywords internal
fn_n_superchains_of_n_chains_sampling <- function(
        n_chains_sampling
) {
        if (n_chains_sampling < 16L) {
                n_superchains <- as.integer(x = n_chains_sampling)
        } else if (n_chains_sampling <= 31L) {
                n_superchains <- as.integer(x = round(x = n_chains_sampling / 2))
        } else if (n_chains_sampling <= 63L) {
                n_superchains <- as.integer(x = round(x = n_chains_sampling / 4))
        } else if (n_chains_sampling <= 127L) {
                n_superchains <- as.integer(x = round(x = n_chains_sampling / 8))
        } else {
                n_superchains <- as.integer(x = round(x = n_chains_sampling / 16))
        }
        return(n_superchains)
}





















