# figures.R -- figures for Q1-Q3, built from the CSVs the simulation scripts write.
#
# Usage (from the R/ folder):
#   Rscript figures.R <out-dir> <results-dir> [<fig-dir>]
#     <out-dir>      folder with the q1_*, q2_*, q3_* CSVs
#     <results-dir>  repo results/ folder (targets.json and fit_s3adj_balanced_lag.json)
#     <fig-dir>      where to write the figures (default: <out-dir>)
#
# Visual idea shared by all three figures: a chain is drawn as a string of beads,
# one bead per reader, and a bead's colour is that reader's category breadth
# (pale = strict, like the DSM text; dark = broad). The same colour scale is used
# everywhere, so colours can be compared across figures.

suppressPackageStartupMessages({
  library(ggplot2)
  library(patchwork)
  library(jsonlite)
})

args    <- commandArgs(trailingOnly = TRUE)
out_dir <- if (length(args) >= 1) args[1] else "out"
res_dir <- if (length(args) >= 2) args[2] else "../../../results"
fig_dir <- if (length(args) >= 3) args[3] else out_dir
dir.create(fig_dir, showWarnings = FALSE, recursive = TRUE)
rd <- function(f) read.csv(file.path(out_dir, f), check.names = FALSE)
source("chain_model.R")

# ---- look ---------------------------------------------------------------------
FONT   <- "Alegreya"                     # a book serif, close to the LaTeX body text
ink    <- "#1E2A32"
soft   <- "#4F565B"
hair   <- "#D9D4CC"
accent <- "#B5452B"                      # used sparingly, for the point of each panel
ramp   <- c("#F6F0E4", "#EBD3AE", "#D9A774", "#BF7446", "#94432B", "#5A2418")
BR     <- c(.14, .24)                    # breadth range of the shared colour scale (DSM text = 5%)

scale_breadth <- function(name = "Reader's category breadth", ...) {
  scale_fill_gradientn(colours = ramp, limits = BR, oob = scales::squish,
                       breaks = seq(.14, .24, .02), labels = function(x) pct(x),
                       name = name, ...)
}

theme_bead <- function(base = 12) {
  theme_minimal(base_size = base, base_family = FONT) +
    theme(
      text = element_text(colour = ink),
      axis.text = element_text(colour = soft, size = base - 1),
      axis.title = element_text(colour = soft, size = base - .5),
      panel.grid = element_blank(),
      axis.line.x = element_line(colour = hair, linewidth = .4),
      axis.ticks.x = element_line(colour = hair, linewidth = .4),
      axis.ticks.length = unit(3, "pt"),
      plot.title = element_text(size = base + 2.5, face = "bold", hjust = 0,
                                margin = margin(b = 2)),
      plot.subtitle = element_text(size = base, colour = soft, face = "italic", hjust = 0,
                                   margin = margin(b = 8), lineheight = 1),
      plot.title.position = "plot",
      plot.tag = element_text(size = base + 3, face = "bold", colour = accent),
      strip.text = element_text(hjust = 0, face = "bold", size = base, colour = ink),
      legend.title = element_text(size = base - 1, colour = soft),
      legend.text = element_text(size = base - 1.5, colour = soft, lineheight = .85),
      plot.background = element_rect(fill = "white", colour = NA),
      plot.margin = margin(8, 10, 6, 10)
    )
}
colourbar <- guide_colourbar(barwidth = unit(110, "pt"), barheight = unit(5, "pt"),
                             title.position = "top", ticks = FALSE)
pct <- function(x, d = 0) paste0(formatC(100 * x, format = "f", digits = d), "%")
save_fig <- function(p, name, w, h) {
  ggsave(file.path(fig_dir, paste0(name, ".pdf")), p, width = w, height = h, device = cairo_pdf)
  ggsave(file.path(fig_dir, paste0(name, ".png")), p, width = w, height = h, dpi = 300, bg = "white")
}

# ==============================================================================
# Figure 1 -- chain length
# ==============================================================================
tr <- rd("q1_trajectories.csv"); pw <- rd("q1_power_by_generation.csv")
fb <- rd("q1_power_fixed_budget.csv"); tj <- fromJSON(file.path(res_dir, "targets.json"))
G1 <- 15
wide <- function(f) {
  d <- tr[tr$fit == f & tr$gen <= G1, ]
  data.frame(gen = 1:G1, V = d$mean[d$outcome == "V"], breadth = d$mean[d$outcome == "breadth"])
}
s3 <- wide("study3"); s2 <- wide("study2")
obs <- data.frame(gen = 1:7, V = tj[["3adj"]]$V_mean, se = tj[["3adj"]]$V_se)
plateau <- mean(tr$mean[tr$fit == "study3" & tr$outcome == "V" & tr$gen >= 20])

p1a <- ggplot() +
  annotate("rect", xmin = .5, xmax = 7.5, ymin = .14, ymax = .55, fill = "#F4F1EC") +
  annotate("text", x = 7.3, y = .535, label = "observed in the experiment",
           hjust = 1, family = FONT, size = 3.9, colour = soft, fontface = "italic") +
  geom_hline(yintercept = plateau, colour = accent, linewidth = .35, linetype = "21") +
  annotate("text", x = G1 + .4, y = plateau + .03, label = paste0("plateau ", pct(plateau)),
           hjust = 1, family = FONT, size = 4.0, colour = accent) +
  geom_path(data = s2, aes(gen, V), colour = "#B9B3AA", linewidth = .5) +
  geom_point(data = s2, aes(gen, V), shape = 21, size = 2.3, fill = "white",
             colour = "#B9B3AA", stroke = .5) +
  annotate("text", x = G1 + .4, y = tail(s2$V, 1) - .022, label = "Study 2 fit",
           hjust = 1, family = FONT, size = 3.9, colour = "#7D766B") +
  geom_linerange(data = obs, aes(gen, ymin = V - se, ymax = V + se), colour = ink,
                 linewidth = .45) +
  geom_point(data = obs, aes(gen, V), shape = 23, size = 1.9, fill = ink, colour = ink) +
  geom_path(data = s3, aes(gen, V), colour = ink, linewidth = .6) +
  geom_point(data = s3, aes(gen, V, fill = breadth), shape = 21, size = 4.6,
             colour = ink, stroke = .45) +
  annotate("curve", x = 4.6, y = .30, xend = 3.15, yend = .395, curvature = -.3,
           colour = accent, linewidth = .4, arrow = arrow(length = unit(4, "pt"), type = "closed")) +
  annotate("text", x = 4.75, y = .295, hjust = 0, vjust = 1, family = FONT, size = 4.0,
           colour = accent, lineheight = .95,
           label = "90% of the drift has happened\nby the third reader") +
  annotate("text", x = 1.3, y = .19, hjust = 0, family = FONT, size = 3.8, colour = soft,
           label = "◆ observed, Study 3 (± 1 SE)") +
  scale_breadth(guide = colourbar) +
  scale_x_continuous(breaks = c(1, 3, 5, 7, 10, 15), expand = expansion(add = .6)) +
  scale_y_continuous(labels = function(x) pct(x), limits = c(.14, .55), breaks = seq(.2, .5, .1)) +
  labs(title = "Longer chains do not drift further",
       subtitle = "Each bead is one simulated reader (Study 3 fit); its colour is that reader's category breadth",
       x = "Reader's place in the chain", y = "Say Vincent has ADHD") +
  theme_bead() +
  theme(legend.position = c(.8, .2), legend.direction = "horizontal")

# B: power heat-table
pg <- pw[pw$fit == "study3" & pw$outcome == "V" & pw$gen <= 10, ]
pg$row <- factor(pg$chains, rev(sort(unique(pg$chains))))
p1b <- ggplot(pg, aes(gen, row)) +
  geom_tile(aes(fill = power), colour = "white", linewidth = 1.2) +
  geom_text(aes(label = round(100 * power), colour = power > .62), family = FONT, size = 3.9) +
  geom_tile(data = pg[pg$power >= .8, ], fill = NA, colour = accent, linewidth = .45,
            width = .9, height = .86) +
  scale_fill_gradientn(colours = c("#F4F1EC", "#C9D3D8", "#7E97A5", "#2F4E61"),
                       limits = c(0, 1), guide = "none") +
  scale_colour_manual(values = c(`FALSE` = ink, `TRUE` = "white"), guide = "none") +
  scale_x_continuous(breaks = 2:10, expand = c(0, 0)) +
  labs(title = "When is the drift detectable?",
       subtitle = "Power (%) to see a change since reader 1;\noutlined = at least 80%",
       x = "Reader compared with reader 1", y = "Chains") +
  theme_bead() + theme(axis.line.x = element_blank(), axis.ticks.x = element_blank(),
                       axis.text.y = element_text(colour = ink))

# C: a menu of designs for 1,000 people
Ls <- c(2, 3, 5, 7, 10, 20)
mf <- fb[fb$fit == "study3" & fb$outcome == "V" & fb$N == 1000 & fb$L %in% Ls, ]
mf$y <- rev(seq_along(Ls))[match(mf$L, Ls)]
best <- mf$L[which.max(mf$power_later_mean)]
beads <- do.call(rbind, lapply(seq_len(nrow(mf)), function(i) {
  k <- min(mf$L[i], 9)
  data.frame(y = mf$y[i], x = seq(0, by = .32, length.out = k),
             breadth = s3$breadth[seq_len(k)])
}))
bx <- 4.7; bw <- 2.5
p1c <- ggplot() +
  geom_line(data = beads, aes(x, y, group = y), colour = ink, linewidth = .35) +
  geom_point(data = beads, aes(x, y, fill = breadth), shape = 21, size = 2.4,
             colour = ink, stroke = .35) +
  annotate("text", x = 2.92, y = mf$y[mf$L %in% c(10, 20)], label = "…", family = FONT,
           size = 4, colour = ink) +
  geom_text(data = mf, aes(x = 3.3, y = y, label = paste0("× ", C)), hjust = 0,
            family = FONT, size = 4.1, colour = ink) +
  geom_segment(data = mf, aes(x = bx, xend = bx + bw, y = y, yend = y), colour = "#EFEBE5",
               linewidth = 3) +
  geom_segment(data = mf, aes(x = bx, xend = bx + bw * power_later_mean, y = y, yend = y,
                              colour = L == best), linewidth = 3) +
  geom_text(data = mf, aes(x = bx + bw + .1, y = y,
                           label = round(100 * power_later_mean)),
            hjust = 0, family = FONT, size = 3.9, colour = ink) +
  annotate("segment", x = bx + bw * .8, xend = bx + bw * .8, y = .5, yend = length(Ls) + .45,
           colour = soft, linewidth = .3, linetype = "22") +
  annotate("text", x = bx + bw * .8, y = length(Ls) + .75, label = "80%", family = FONT,
           size = 2.9, colour = soft) +
  annotate("text", x = c(0, 3.3, bx), y = length(Ls) + .75, hjust = 0,
           label = c("one chain", "chains", "power"), family = FONT, size = 3.8,
           colour = soft, fontface = "italic") +
  scale_colour_manual(values = c(`FALSE` = "#7E97A5", `TRUE` = accent), guide = "none") +
  scale_breadth(guide = "none") +
  scale_x_continuous(limits = c(-.2, 7.9), expand = c(0, 0)) +
  scale_y_continuous(limits = c(.4, length(Ls) + 1), expand = c(0, 0)) +
  labs(title = "1,000 people: short chains win",
       subtitle = "The same budget cut into chains of 2 to 20;\nlater readers compared with reader 1") +
  theme_bead() + theme(axis.text = element_blank(), axis.title = element_blank(),
                       axis.line.x = element_blank(), axis.ticks.x = element_blank())

f1 <- p1a / (p1b | p1c) + plot_layout(heights = c(1.25, 1)) + plot_annotation(tag_levels = "a")
save_fig(f1, "fig_q1_chain_length", 9, 8.2)

# ==============================================================================
# Figure 2 -- people who do not pass the text on
# ==============================================================================
cs <- rd("q2_carer_share.csv"); ds <- rd("q2_designs.csv")
mean_breadth <- tr$mean[tr$fit == "study3" & tr$outcome == "breadth"]   # by reader position
NB <- 9; GMAX <- 24
qs <- c(.5, .8, .95)
strips <- do.call(rbind, lapply(qs, function(q) {
  set.seed(round(100 * q) + 3)
  L <- sort(pmin(rgeom(NB, 1 - q) + 1, 100))
  do.call(rbind, lapply(seq_len(NB), function(i) {
    g <- seq_len(min(L[i], GMAX))
    data.frame(q = q, chain = i, gen = g, L = L[i], breadth = mean_breadth[g])
  }))
}))
strips$panel <- factor(strips$q, qs,
  sprintf("%d%% pass it on  (average chain: %s readers)", round(100 * qs), c("2", "5", "20")))
ends <- strips[!duplicated(strips[, c("q", "chain")], fromLast = TRUE), ]
ends <- ends[order(ends$q, -ends$chain), ]
ends <- ends[!duplicated(ends[, c("q", "L")]), ]           # label each length once
p2a <- ggplot(strips, aes(gen, chain)) +
  geom_line(aes(group = chain), colour = "#B9B1A5", linewidth = .4) +
  geom_point(aes(fill = breadth), shape = 21, size = 2.5, stroke = .3, colour = "#4A3B30") +
  geom_text(data = ends, aes(x = pmin(gen, GMAX) + .8,
                             label = ifelse(L > GMAX, paste0("→ ", L), L)),
            hjust = 0, family = FONT, size = 3.4, colour = soft) +
  facet_wrap(~panel, ncol = 1, scales = "free_y") +
  scale_breadth(guide = colourbar) +
  scale_x_continuous(breaks = c(1, 5, 10, 15, 20), limits = c(.5, GMAX + 3.2),
                     expand = c(0, 0)) +
  scale_y_continuous(expand = expansion(add = .8)) +
  labs(title = "Who keeps the chain going",
       subtitle = sprintf("%d simulated chains per scenario. A non-carer\nreads but does not pass on, so the chain ends.", NB),
       x = "Reader's place in the chain", y = NULL) +
  theme_bead() + theme(axis.text.y = element_blank(), legend.position = "bottom",
                       panel.spacing = unit(14, "pt"))

cq <- cs[cs$q >= .3, ]
lab_q <- cq[cq$q %in% c(.3, .5, .7, .9, .99), ]
ds$short <- c("333 chains of 3", "143 chains of 7", "random lengths, mean 7", "10 chains of 100")
lab_d <- data.frame(ds[, c("breadth", "power_V", "short")],
                    lx = c(.1735, .2065, .1985, .2135), ly = c(1.0, 1.0, .70, .12),
                    hj = c(.5, 0, 1, 1))
p2b <- ggplot() +
  geom_hline(yintercept = .8, colour = hair, linewidth = .5, linetype = "22") +
  annotate("text", x = .166, y = .815, label = "80%", hjust = 0, vjust = 0, family = FONT,
           size = 3.4, colour = soft) +
  geom_path(data = cq, aes(breadth, power_V), colour = "#A9A194", linewidth = .7) +
  geom_point(data = cq, aes(breadth, power_V), colour = "#A9A194", size = 1.8) +
  geom_text(data = lab_q, aes(breadth, power_V, label = paste0("q = ", q)), family = FONT,
            size = 3.4, colour = "#7D766B", vjust = c(2, -1, -1, .5, .5),
            hjust = c(.5, .5, .5, -.25, -.25)) +
  annotate("text", x = .1665, y = .6, hjust = 0, family = FONT, size = 3.6, colour = "#7D766B",
           lineheight = .95, label = "grey line: random chain\nlengths, q = share of carers") +
  geom_segment(data = lab_d, aes(x = lx, y = ly, xend = breadth, yend = power_V),
               colour = ink, linewidth = .3) +
  geom_point(data = ds, aes(breadth, power_V), shape = 21, size = 4, fill = ink,
             colour = "white", stroke = .8) +
  geom_label(data = lab_d, aes(lx, ly, label = short, hjust = hj), family = FONT, size = 3.7,
             colour = ink, fill = "white", label.size = 0, label.padding = unit(2, "pt")) +
  scale_x_continuous(labels = function(x) pct(x), limits = c(.165, .225),
                     breaks = seq(.17, .22, .01)) +
  scale_y_continuous(labels = function(x) pct(x), limits = c(0, 1.06), breaks = seq(0, 1, .2)) +
  labs(title = "More drift, less power",
       subtitle = "Dots: four designs, each with 1,000 readers",
       x = "Average breadth of everyone reached (drift)", y = "Power to detect the drift") +
  theme_bead() + theme(axis.line.y = element_line(colour = hair, linewidth = .4))

f2 <- (p2a | p2b) + plot_layout(widths = c(1, 1)) + plot_annotation(tag_levels = "a")
save_fig(f2, "fig_q2_mixed_population", 10, 7)

# ==============================================================================
# Figure 3 -- subgroups
# ==============================================================================
dv <- rd("q3_divergence_summary.csv"); names(dv) <- sub("div\\.", "", names(dv))
order3 <- c("All", "18-34", "35-49", "50+", "Past diagnosis", "No past diagnosis")
dw <- reshape(dv[, c("group", "position", "mean", "se")], idvar = "group",
              timevar = "position", direction = "wide")
names(dw) <- c("group", "m1", "se1", "m2", "se2")
dw$group <- factor(dw$group, rev(order3), rev(c("Everyone", "Aged 18–34", "Aged 35–49",
                                                "Aged 50+", "Past diagnosis", "No past diagnosis")))
p3a <- ggplot(dw, aes(y = group)) +
  geom_hline(yintercept = c(2.5, 5.5), colour = "#EEEAE3", linewidth = .4) +
  geom_segment(aes(x = m1 - .006, xend = m2 + .007, yend = group), colour = "#CFC8BD",
               linewidth = .5, arrow = arrow(length = unit(4, "pt"), type = "closed")) +
  geom_errorbarh(aes(xmin = m1 - 1.96 * se1, xmax = m1 + 1.96 * se1), height = 0,
                 colour = accent, linewidth = .45) +
  geom_errorbarh(aes(xmin = m2 - 1.96 * se2, xmax = m2 + 1.96 * se2), height = 0,
                 colour = ink, linewidth = .45) +
  geom_point(aes(x = m1), shape = 21, fill = "white", colour = accent, size = 2.6, stroke = .8) +
  geom_point(aes(x = m2), shape = 21, fill = ink, colour = ink, size = 2.6) +
  annotate("text", x = dw$m1[dw$group == "Everyone"], y = 6.5, label = "reader 1:\nrewrites the DSM",
           family = FONT, size = 3.8, colour = accent, lineheight = .9, vjust = 0) +
  annotate("text", x = dw$m2[dw$group == "Everyone"], y = 6.5, label = "readers 2–6:\nrewrite a lay text",
           family = FONT, size = 3.8, colour = ink, lineheight = .9, vjust = 0) +
  scale_x_continuous(limits = c(.14, .31), breaks = seq(.15, .30, .05)) +
  scale_y_discrete(expand = expansion(add = c(.6, 1.7))) +
  coord_cartesian(clip = "off") +
  labs(title = "Every group rewrites alike",
       subtitle = "1 − cosine(text read, text written), mean ± 95% CI",
       x = "How much the reader changed the text", y = NULL) +
  theme_bead() + theme(axis.text.y = element_text(colour = ink, size = 10))

pm <- rd("q3_pure_vs_mixed.csv")
G3 <- 12
pm <- pm[pm$gen <= G3, ]
rows <- data.frame(
  setting = c("Pure: Age 18-34", "Pure: Age 35-49", "Pure: Age 50+", "Mixed (observed shares)",
              "Pure: Past diagnosis", "Pure: No past diagnosis", "Mixed (observed shares)",
              "Default fit"),
  dimension = c(rep("Age 18-34", 4), rep("Past diagnosis", 3), "Age 18-34"),
  label = c("all aged 18–34", "all aged 35–49", "all aged 50+", "mixed ages",
            "all with a past diagnosis", "all without", "mixed", "one model for everyone"),
  y = c(10, 9, 8, 6.9, 4.9, 3.9, 2.8, 1))
rows$mixed <- grepl("Mixed|Default", rows$setting)
bd <- merge(rows, pm, by = c("setting", "dimension"))
bd$x <- (bd$gen - 1) * .62
xmax <- max(bd$x)
endv <- bd[bd$gen == G3, ]
grp_lab <- data.frame(y = c(10.9, 5.8), label = c("BY AGE", "BY PAST DIAGNOSIS"))
p3b <- ggplot(bd, aes(x, y)) +
  annotate("segment", x = -.2, xend = xmax + 1.6, y = 1.9, yend = 1.9, colour = "#EEEAE3") +
  geom_line(aes(group = y), colour = ink, linewidth = .35) +
  geom_point(aes(fill = breadth, size = ifelse(mixed, 4.4, 3.6)), shape = 21, colour = ink,
             stroke = .4) +
  scale_size_identity() +
  geom_text(data = endv, aes(x = xmax + .55, label = pct(breadth, 1)), hjust = 0,
            family = FONT, size = 4.2, colour = ink, fontface = "bold") +
  geom_text(data = rows, aes(x = -.55, y = y, label = label,
                             fontface = ifelse(mixed, "italic", "plain")),
            hjust = 1, family = FONT, size = 4.1, colour = ink) +
  geom_text(data = grp_lab, aes(x = -.55, y = y, label = label), hjust = 1, family = FONT,
            size = 2.8, colour = soft) +
  annotate("text", x = xmax + .55, y = 10.9, label = "settles at", hjust = 0,
           family = FONT, size = 3.5, colour = soft) +
  annotate("text", x = c(0, xmax), y = .25, label = c("reader 1", paste("reader", G3)),
           family = FONT, size = 3.6, colour = soft) +
  scale_breadth(guide = colourbar) +
  scale_x_continuous(limits = c(-4.6, xmax + 2.3), expand = c(0, 0)) +
  scale_y_continuous(limits = c(0, 11.2), expand = c(0, 0)) +
  labs(title = "A chain settles at the average of its readers",
       subtitle = "Simulated chains of one group, a realistic mix, or the default model") +
  theme_bead() + theme(axis.text = element_blank(), axis.title = element_blank(),
                       axis.line.x = element_blank(), axis.ticks.x = element_blank(),
                       legend.position = "bottom", legend.justification = c(.75, 0))

f3 <- (p3a | p3b) + plot_layout(widths = c(1, 1.45)) + plot_annotation(tag_levels = "a")
save_fig(f3, "fig_q3_subgroups", 11, 5.6)

cat("Figures written to", normalizePath(fig_dir), "\n")
