library(tidyverse)
source("src/utils.R")

read.csv("exp1/results/summary.csv") %>%
  group_by(dataset_name) %>%
  summarize(
    rep_over_prob = 100*mean(mp_score > p_score),
    rep_advantage = mean(mp_score - p_score),
    rep_advantage_sd = sd(mp_score - p_score)
  ) %>%
  arrange(desc(rep_over_prob)) %>%
  mutate(dataset_order = row_number()) %>%
  left_join(blamp.info, by = "dataset_name") %>%
  mutate(phenomenon = factor(phenomenon,
         levels = pheno.levels,
         labels = pheno.labels)) -> dat

dat %>%
  ggplot(aes(x = dataset_order, y = rep_over_prob, fill = phenomenon)) +
  geom_bar(stat = "identity") +
  theme_minimal() +
  scale_fill_manual(values = pheno.colours) +
  labs(y = "% models: MP Rep > MP Prob") +
  theme(axis.title.x = element_blank(),
        axis.text.x = element_blank()) -> p

ggsave("exp1/figs/rep_v_score.pdf", p, width = 6, height = 2.5)


dat %>%
  ggplot(aes(x = dataset_order, y = rep_advantage, colour = phenomenon)) +
  geom_hline(yintercept = 0, color = "grey20", linetype = "dashed") +
  geom_pointrange(aes(ymin = rep_advantage - rep_advantage_sd,
                      ymax = rep_advantage + rep_advantage_sd),
                      size = 0.1) +
  theme_minimal() +
  scale_colour_manual(values = pheno.colours) +
  labs(y = "Mean MP Rep advantage") +
  theme(axis.title.x = element_blank(),
        axis.text.x = element_blank()) -> p

ggsave("exp1/figs/rep_advantage.pdf", p, width = 6, height = 2.5)