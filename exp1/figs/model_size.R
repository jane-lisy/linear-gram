library(tidyverse)
source("src/utils.R")

metric.levels <- c("acc_score", "mp_score", "score")
metric.labels <- c("Acc Rep", "MP Rep", "MP Prob")

p.dat <- read.csv("aux/results/p.csv")

read.csv("exp1/results/summary.csv") %>%
  left_join(p.dat, by = c("model", "dataset_name")) %>%
  # filter(family == "Pythia") %>%
  group_by(model) %>%
  summarize(acc_score = mean(acc_score),
            mp_score = mean(mp_score),
            score = mean(score)) %>%
  #mutate(tmp = mp_score - score) %>%
  #arrange(tmp) %>%
  left_join(model.info, by = "model") %>%
  mutate(model = factor(model, levels = model.order)) %>%
  mutate(model_id = as.numeric(model)) %>%
  pivot_longer(cols = c("acc_score", "mp_score", "score"),
               names_to = "metric", values_to = "score") %>%
  mutate(metric = factor(metric,
                         levels = metric.levels,
                         labels = metric.labels)) %>%
  ggplot(aes(x = metric, y = score,
             colour = model_id, group = model)) +
  geom_line(position = position_dodge(0.5)) +
  geom_point(position = position_dodge(0.5), size = 1) +
  theme_minimal() +
  labs(y = "Mean score/accuracy", x = "Metric") +
  #scale_colour_distiller() +
  ylim(0.5, 1) +
  theme(#axis.text.x = element_text(angle = 45, hjust = 1),
        legend.position = "none") -> p

ggsave("exp1/figs/model_size.pdf", p, width = 3, height = 3)
