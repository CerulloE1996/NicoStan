##
## ---- R_fn_find_bridgestan_path.R --------------------------------------------------------------------------------------------
##
## Bundled BridgeStan runtime lookup inside the installed NicoStan package.
## External ~/.bridgestan, ~/.cmdstan, BRIDGESTAN, and CMDSTAN paths are never read.
##


##
## ---- Bundled BridgeStan directory inside NicoStan ---------------------------------------------------------------------------
##
#' Bundled BridgeStan directory shipped inside NicoStan
#'
#' Resolves the self-contained BridgeStan runtime inside the installed NicoStan package,
#' verifies the bundled stanc binary and custom bridgestan.cpp source exist, and binds
#' BRIDGESTAN to that bundled directory without consulting external Stan or BridgeStan paths.
#'
#' @return Normalized path to the bundled BridgeStan runtime directory.
#' @keywords internal
R_fn_bundled_bridgestan_path <-  function() {

        bundled_dir <-  ""
        if (exists(
                  x = "fn_file_of_the_one_NicoStan_install",
                  mode = "function")) {
                bundled_dir <-  fn_file_of_the_one_NicoStan_install(
                      "bridgestan",
                      package = "NicoStan",
                      mustWork = TRUE)
        } else {
                source_tree_candidate <-  file.path(
                      getwd(),
                      "..",
                      "inst",
                      "bridgestan")
                if (dir.exists(source_tree_candidate)) {
                        bundled_dir <-  source_tree_candidate
                } else {
                        bundled_dir <-  system.file(
                              "bridgestan",
                              package = "NicoStan",
                              mustWork = TRUE)
                }
        }
        bundled_dir <-  normalizePath(
              path = bundled_dir,
              mustWork = TRUE)
        bundled_stanc <-  file.path(
              bundled_dir,
              "bin",
              if (identical(x = .Platform$OS.type, y = "windows")) "stanc.exe" else "stanc")
        bundled_bridgestan_cpp <-  file.path(
              bundled_dir,
              "src",
              "bridgestan.cpp")
        if (!file.exists(bundled_stanc)) {
                stop(
                      "NicoStan bundled stanc compiler is missing: ",
                      bundled_stanc)
        }
        if (!file.exists(bundled_bridgestan_cpp)) {
                stop(
                      "NicoStan bundled bridgestan.cpp source is missing: ",
                      bundled_bridgestan_cpp)
        }
        Sys.setenv(BRIDGESTAN = bundled_dir)
        return(bundled_dir)

}


##
## ---- Public accessor returning NicoStan's bundled BridgeStan directory ------------------------------------------------------
##
#' bridgestan_path
#' @export
bridgestan_path <-  function() {

        bundled_dir <-  R_fn_bundled_bridgestan_path()
        return(bundled_dir)

}
