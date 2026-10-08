library(tidyverse)
source("src/utils.R")

read.csv("analyses/layers.csv") %>%
  left_join(blimp.info, by = "dataset_name") %>%
  group_by(phenomenon, model_name, layer) %>%
  summarize(accuracy = mean(accuracy),
          null_diff = mean(null_diff)) %>%
  ggplot(aes(x = layer, y = accuracy)) +
  facet_wrap(~model_name, scales = "free_x") +
  geom_smooth(aes(colour = phenomenon, fill = phenomenon),
              linewidth = 1, alpha = 0.2) +
  theme_minimal() +
  theme(legend.position = "bottom") -> p

ggsave("figs/layers.pdf", p, width = 8, height = 4)
