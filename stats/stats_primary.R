#!/usr/bin/env Rscript
# p2/stats_primary.R -- pre-specified primary analyses (docs/endpoints-2026-11-03.md §2, §3, §11).
# Committed before any locked-test evaluation. Inputs (CSV, long format):
#   --scores blind/scores_unblinded.csv   (locked test: id, roi, method, psnr, ssim, dice, porosity, porosity_hr)
#   --task   out/figures/p2_fig6_hr_vs_interp_vs_sr_source.csv (task metrics HR vs modality per ROI)
# Outputs: <out>/primary_*.csv (effect, 95% CI, TOST 90% CI, Holm-adjusted p, n at every level).
suppressPackageStartupMessages({library(lme4); library(stats)})
args <- commandArgs(TRUE); get <- function(k, d = NA) { i <- match(k, args); if (is.na(i)) d else args[i + 1] }
out <- get("--out", "stats_out"); dir.create(out, showWarnings = FALSE, recursive = TRUE)
set.seed(0); B <- 2000

boot_specimen <- function(df, fun) {   # cluster bootstrap: specimens, then ROIs within specimen
  sp <- unique(df$specimen)
  replicate(B, { s <- sample(sp, length(sp), TRUE)
    d <- do.call(rbind, lapply(s, function(k) { x <- df[df$specimen == k, ]; x[sample(nrow(x), nrow(x), TRUE), ] }))
    fun(d) })
}
tost <- function(d, margin) {          # paired differences d; 90% CI inside +/- margin
  n <- length(d); m <- mean(d); se <- sd(d) / sqrt(n); q <- qt(0.95, n - 1)
  p1 <- pt((m + margin) / se, n - 1, lower.tail = FALSE); p2 <- pt((m - margin) / se, n - 1)
  data.frame(n = n, mean_diff = m, ci90_lo = m - q * se, ci90_hi = m + q * se, margin = margin,
             p_tost = max(p1, p2), equivalent = (m - q * se > -margin) & (m + q * se < margin))
}

sc <- get("--scores")
if (!is.na(sc) && file.exists(sc)) {
  s <- read.csv(sc)
  s$specimen <- sub("_r[0-9p]+$", "", s$roi); s$rung <- sub("^.*_(r[0-9p]+)$", "\\1", s$roi)
  base <- s[s$method == "input_linear", c("roi", "ssim", "dice")]; names(base)[2:3] <- c("ssim_base", "dice_base")
  m <- merge(s[s$method != "input_linear", ], base, by = "roi")
  m$dssim <- m$ssim - m$ssim_base; m$ddice <- m$dice - m$dice_base
  res <- do.call(rbind, lapply(split(m, list(m$method, m$rung), drop = TRUE), function(d) {
    bs <- boot_specimen(d, function(x) mean(x$dssim)); bd <- boot_specimen(d, function(x) mean(x$ddice))
    data.frame(method = d$method[1], rung = d$rung[1], n_specimens = length(unique(d$specimen)), n_rois = nrow(d),
               dssim = mean(d$dssim), dssim_lo = quantile(bs, .025), dssim_hi = quantile(bs, .975),
               ddice = mean(d$ddice), ddice_lo = quantile(bd, .025), ddice_hi = quantile(bd, .975),
               dice_criterion_met = quantile(bd, .025) >= 0.05,
               porosity_tost = tost(100 * (d$porosity - d$porosity_hr), 2.5)$equivalent)
  }))
  write.csv(res, file.path(out, "primary_locked_test.csv"), row.names = FALSE)
  # worst cases (reported, not only means)
  worst <- do.call(rbind, lapply(split(m, m$method), function(d) d[which.min(d$ddice), c("method", "roi", "dice", "dice_base", "ssim")]))
  write.csv(worst, file.path(out, "primary_locked_worst_cases.csv"), row.names = FALSE)
}

tk <- get("--task")
if (!is.na(tk) && file.exists(tk)) {
  t <- read.csv(tk); margins <- c(porosity = 0.025, pore_lt_d50_um = 0.10, tau_0 = 0.1, log10K_equivalent_0 = 0.5)
  rows <- list()
  for (mod in c("interp", grep("^sr__", sub("^porosity__", "", grep("^porosity__", names(t), value = TRUE)), value = TRUE))) {
    for (k in names(margins)) {
      a <- paste0(k, "__hr"); b <- paste0(k, "__", mod); if (!all(c(a, b) %in% names(t))) next
      d <- t[[b]] - t[[a]]; if (k == "pore_lt_d50_um") d <- d / t[[a]]
      d <- d[is.finite(d)]; if (length(d) < 3) next
      r <- tost(d, margins[[k]]); r$metric <- k; r$modality <- mod
      t$specimen <- t$group; dd <- data.frame(diff = t[[b]] - t[[a]], specimen = t$group)
      fit <- try(lmer(diff ~ 1 + (1 | specimen), data = dd[is.finite(dd$diff), ]), silent = TRUE)
      if (!inherits(fit, "try-error")) { ci <- confint(fit, method = "boot", nsim = 500, parm = "(Intercept)", quiet = TRUE)
        r$lmm_est <- fixef(fit)[1]; r$lmm_lo <- ci[1]; r$lmm_hi <- ci[2] }
      rows[[length(rows) + 1]] <- r
    }
  }
  if (length(rows)) { r <- do.call(rbind, rows); r$p_holm <- p.adjust(r$p_tost, "holm")
    write.csv(r, file.path(out, "primary_fig6_tost.csv"), row.names = FALSE) }
}
writeLines(capture.output(sessionInfo()), file.path(out, "sessionInfo.txt"))
