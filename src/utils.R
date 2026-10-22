library(tidyverse)
library(paletteer)

# model ordering: by param count
model.info <- read.csv("manual/models.csv")
model.info %>%
  arrange(params) %>%
  pull(model) -> model.order

# region ordering/labels
region.levels <- c(2, 1, 0)
region.labels <- c("Pre-crit", "Critical", "Final")

# general phenomenon ordering
pheno.info <- read.csv("manual/phenomenon.csv")
pheno.levels <- pheno.info$level
pheno.labels <- pheno.info$label

# pheno colouring
pheno.base.colours <- paletteer_d("ochRe::olsen_seq")
# add three colours (purple range) for the last three phenomena
pheno.colours <- c(pheno.base.colours, "#2D1650FF", "#613D96FF", "#9F85C7FF")

# make into named vector for ggplot
names(pheno.colours) <- pheno.labels # pheno.levels

# BLiMP-related constants
read.csv("stim/meta/blimp_info.csv") -> blimp.info #%>%
  #filter(pfx != "none") -> blimp.info
blimp.info %>%
  # arrange by phenomenon (pheno.levels) then dataset (alphabetically)
  arrange(factor(phenomenon, levels = pheno.levels),
          dataset_name) %>%
  pull(dataset_name) -> blimp.dataset.levels
blimp.info %>%
  group_by(phenomenon) %>%
  mutate(phenomenon = factor(phenomenon, levels = pheno.levels)) %>%
  summarize(n = n()) %>%
  mutate(cum_n = cumsum(n) + 0.5) %>%
  pull(cum_n) -> blimp.boundaries
blimp.boundaries <- c(0.5, blimp.boundaries) # for left edge

# scamp ordering/labels
scamp.info <- read.csv("stim/meta/scamp_info.csv")
scamp.info %>%
  arrange(factor(phenomenon, levels = pheno.levels),
          dataset_name) %>%
  pull(dataset_name) -> scamp.dataset.levels
scamp.info %>%
  group_by(phenomenon) %>%
  mutate(phenomenon = factor(phenomenon, levels = pheno.levels)) %>%
  summarize(n = n()) %>%
  mutate(cum_n = cumsum(n) + 0.5) %>%
  pull(cum_n) -> scamp.boundaries
scamp.boundaries <- c(0.5, scamp.boundaries) # for left edge


scamp.info %>%
  mutate(base_name = str_remove(dataset_name, "_plausible|_implausible")) %>%
  arrange(factor(phenomenon, levels = pheno.levels),
          base_name) %>%
  distinct(base_name) %>%
  pull(base_name) -> scamp.base.levels
scamp.info %>%
  mutate(base_name = str_remove(dataset_name, "_plausible|_implausible")) %>%
  select(base_name, phenomenon) %>%
  distinct() %>%
  group_by(phenomenon) %>%
  mutate(phenomenon = factor(phenomenon, levels = pheno.levels)) %>%
  summarize(n = n()) %>%
  mutate(cum_n = cumsum(n) + 0.5) %>%
  pull(cum_n) -> scamp.base.boundaries
scamp.base.boundaries <- c(0.5, scamp.base.boundaries) # for left edge

# BLiMP + SCaMP constants
bind_rows(read.csv("stim/meta/scamp_info.csv"),
          read.csv("stim/meta/blimp_info.csv")) %>%
  arrange(factor(phenomenon, levels = pheno.levels),
          dataset_name) -> blamp.info

blamp.dataset.levels <- blamp.info$dataset_name
blamp.info %>%
  arrange(factor(phenomenon, levels = pheno.levels),
          dataset_name) %>%
  mutate(phenomenon = factor(phenomenon, levels = pheno.levels)) %>%
  group_by(phenomenon) %>%
  summarize(n = n()) %>%
  mutate(cum_n = cumsum(n) + 0.5) %>%
  pull(cum_n) -> blamp.boundaries
blamp.boundaries <- c(0.5, blamp.boundaries) # for left edge

# extra-grammatical constants
read.csv("stim/meta/other.csv") -> extra.info

benchmark.order <- unique(extra.info$benchmark)

extra.dataset.levels <- extra.info$dataset_name
extra.info %>%
  mutate(benchmark = factor(benchmark, levels = benchmark.order)) %>%
  group_by(benchmark) %>%
  summarize(n = n()) %>%
  mutate(cum_n = cumsum(n) + 0.5) %>%
  pull(cum_n) -> extra.boundaries
extra.boundaries <- c(0.5, extra.boundaries) # for left edge

heatmap_blimp_base <- function(dat, linewidth = 0.5) {
  # assumes that dat is already factorized
  # assumes that measure is in column "value"
  p <- ggplot(dat, aes(x = fit_dataset, y = eval_dataset, fill = value)) +
    geom_tile() +
    geom_vline(xintercept = c(0.5, blimp.boundaries),
               color = "black", linewidth = linewidth) +
    geom_hline(yintercept = c(0.5, blimp.boundaries),
               color = "black", linewidth = linewidth) +
    geom_vline(xintercept = c(0.5, 40.5),
               color = "black", linewidth = linewidth) +
    geom_hline(yintercept = c(0.5, 40.5),
               color = "black", linewidth = linewidth) +
    #geom_vline(xintercept = c(0.5, field.boundaries$cum_n), color = "black", linewidth = linewidth) +
    #geom_hline(yintercept = c(0.5, field.boundaries$cum_n), color = "black", linewidth = linewidth) +
    labs(
      x = "Fit Dataset",
      y = "Eval Dataset",
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5)
    )
  return(p)
}

heatmap_base <- function(dat) {
  # assumes that dat is already factorized
  # assumes that measure is in column "value"
  p <- ggplot(dat, aes(x = fit_dataset, y = eval_dataset, fill = value)) +
    geom_tile() +
    labs(
      x = "Fit Dataset",
      y = "Eval Dataset",
    ) +
    theme_minimal() +
    theme(
      plot.title = element_text(hjust = 0.5)
    )
  return(p)
}

heatmap_decoding <- function(dat, nolabs = FALSE, blimp = TRUE, numbers = FALSE, linewidth = 0.5){
  if (blimp) {
    p <- heatmap_blimp_base(dat, linewidth = linewidth)
  } else {
    p <- heatmap_base(dat)
  }
  p <- p +
    scale_fill_distiller(palette = "RdBu", limits = c(0, 100), direction = 1) +
    labs(fill = "Accuracy")
  if (nolabs) {
    p <- p + theme(axis.text.x = element_blank(),
                   axis.text.y = element_blank())
  } else if (numbers) {
     # let the axis be numbers
      p <- p +
        scale_x_discrete(labels = 1:length(levels(dat$fit_dataset))) +
        scale_y_discrete(labels = 1:length(levels(dat$eval_dataset))) +
        theme(axis.text = element_text(size = 5)) +
        theme(axis.text.x = element_text(angle = 90, hjust = 1, vjust = 0.5, margin = margin(t = -2))) +
        theme(axis.text.y = element_text(margin = margin(r = -2)))
  }
  return(p)
}