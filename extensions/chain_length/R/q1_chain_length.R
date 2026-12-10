# Q1: how chain length changes the drift and the power to detect it.
# Usage: Rscript q1_chain_length.R <results-dir> <out-dir>
args <- commandArgs(TRUE); res_dir <- if (length(args) > 0) args[1] else "../../../results"
out_dir <- if (length(args) > 1) args[2] else "."
source("chain_model.R")   # run from the R/ folder

fits <- list(study3 = "fit_s3adj_balanced_lag.json", study2 = "fit_s2_balanced_lag.json")
G <- 60; POOL <- 40000
traj <- list(); pw_gen <- list(); budget <- list(); summ <- list()
for (nm in names(fits)) {
  p <- read_params(file.path(res_dir, fits[[nm]]))
  o <- simulate_chains(p, C = POOL, G = G, seed = 11)
  for (k in c("V", "S", "P", "breadth")) {
    m <- colMeans(o[[k]])
    traj[[length(traj) + 1]] <- data.frame(fit = nm, outcome = k, gen = 1:G, mean = m)
    if (k == "breadth") next
    plateau <- mean(m[31:G]); g90 <- which(m - m[1] >= 0.9 * (plateau - m[1]))[1]
    first80 <- sapply(c(25, 50, 100, 220, 500), function(C) {
      pw <- sapply(2:G, function(g) power_from_diff(o[[k]][, g] - o[[k]][, 1], C))
      if (any(pw >= .8)) which(pw >= .8)[1] + 1 else NA })
    summ[[length(summ) + 1]] <- data.frame(fit = nm, outcome = k, gen1 = m[1], plateau = plateau,
      gen_to_90pct = g90, first80_C25 = first80[1], first80_C50 = first80[2],
      first80_C100 = first80[3], first80_C220 = first80[4], first80_C500 = first80[5])
    for (C in c(50, 100, 220, 500))
      pw_gen[[length(pw_gen) + 1]] <- data.frame(fit = nm, outcome = k, chains = C, gen = 2:G,
        power = sapply(2:G, function(g) power_from_diff(o[[k]][, g] - o[[k]][, 1], C)))
    for (N in c(700, 1000, 1540)) for (L in 2:G) {
      C <- N %/% L; if (C < 3) break
      d_last <- o[[k]][, L] - o[[k]][, 1]
      d_late <- rowMeans(o[[k]][, 2:L, drop = FALSE]) - o[[k]][, 1]
      budget[[length(budget) + 1]] <- data.frame(fit = nm, outcome = k, N = N, L = L, C = C,
        power_last = power_from_diff(d_last, C), power_later_mean = power_from_diff(d_late, C))
    }
  }
  if (nm == "study3") {   # Monte Carlo check of the normal approximation
    set.seed(3); Z <- qnorm(.975)
    hits <- replicate(2000, { i <- sample(POOL, 220); d <- o$V[i, 7] - o$V[i, 1]
      abs(mean(d)) / (sd(d) / sqrt(220)) > Z })
    cat(sprintf("MC check (Vincent, 220 chains, gen 7): Monte Carlo %.3f vs formula %.3f\n",
                mean(hits), power_from_diff(o$V[, 7] - o$V[, 1], 220)))
  }
}
write.csv(do.call(rbind, traj), file.path(out_dir, "q1_trajectories.csv"), row.names = FALSE)
write.csv(do.call(rbind, pw_gen), file.path(out_dir, "q1_power_by_generation.csv"), row.names = FALSE)
write.csv(do.call(rbind, budget), file.path(out_dir, "q1_power_fixed_budget.csv"), row.names = FALSE)
s <- do.call(rbind, summ); write.csv(s, file.path(out_dir, "q1_summary.csv"), row.names = FALSE)
print(s, digits = 3)
