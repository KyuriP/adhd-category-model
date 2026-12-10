# Q2: chains that stop when they reach someone who does not pass the text on.
# Each reader passes the text on ("carer") with probability q, so chain length
# L is geometric: P(L >= g) = q^(g-1), capped at G_MAX. Carers and non-carers
# share the fitted parameters, so q only changes chain lengths. A reader's view
# depends only on earlier readers, so full chains are simulated once and cut at L.
# Usage (from the R/ folder): Rscript q2_mixed_population.R <results-dir> <out-dir>
args <- commandArgs(TRUE); res_dir <- if (length(args) > 0) args[1] else "../../../results"
out_dir <- if (length(args) > 1) args[2] else "."
source("chain_model.R")

G_MAX <- 100; POOL <- 40000; N_BUDGET <- 1000
p <- read_params(file.path(res_dir, "fit_s3adj_balanced_lag.json"))
o <- simulate_chains(p, C = POOL, G = G_MAX, seed = 21)

lengths_geom  <- function(q) { set.seed(1); if (q >= 1) rep(G_MAX, POOL) else pmin(rgeom(POOL, 1 - q) + 1, G_MAX) }
lengths_fixed <- function(L) rep(L, POOL)

evaluate <- function(L) {
  alive <- outer(L, 1:G_MAX, ">=")                    # reader g reached in chain c
  n <- sum(alive)
  res <- data.frame(mean_length = mean(L), share_gen3plus = sum(alive[, -(1:2)]) / n)
  for (k in c("V", "S", "P", "breadth")) res[[k]] <- sum(o[[k]] * alive) / n
  for (k in c("V", "P")) {                             # power for a budget of N_BUDGET readers
    keep <- L >= 2
    later <- rowSums((o[[k]] * alive)[, -1, drop = FALSE]) / pmax(rowSums(alive[, -1, drop = FALSE]), 1)
    d <- (later - o[[k]][, 1])[keep]
    C <- N_BUDGET / mean(L) * mean(keep)
    res[[paste0("power_", k)]] <- if (C >= 2) power_from_diff(d, C) else 0
  }
  res
}

carer <- do.call(rbind, lapply(c(0, .3, .5, .7, .8, .9, .95, .99), function(q)
  cbind(q = q, evaluate(lengths_geom(q)))))
designs <- do.call(rbind, list(
  cbind(design = "333 x 3", evaluate(lengths_fixed(3))),
  cbind(design = "143 x 7", evaluate(lengths_fixed(7))),
  cbind(design = "random, mean 7", evaluate(lengths_geom(6 / 7))),
  cbind(design = "10 x 100", evaluate(lengths_fixed(100)))))
write.csv(carer, file.path(out_dir, "q2_carer_share.csv"), row.names = FALSE)
write.csv(designs, file.path(out_dir, "q2_designs.csv"), row.names = FALSE)
print(carer, digits = 3); print(designs, digits = 3)
