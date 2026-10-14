library(tidyverse)
source("src/utils.R")

read.csv("analyses/layers.csv") %>%
  left_join(blimp.info, by = "dataset_name") %>%
  group_by(phenomenon, model_name, layer) %>%
  summarize(accuracy = mean(accuracy),
          null_diff = mean(null_diff)) %>%
  ggplot(aes(x = layer, y = accuracy)) +
  facet_wrap(~model_name, scales = "free_x") +
  #geom_smooth(aes(colour = phenomenon, fill = phenomenon),
  #            linewidth = 1, alpha = 0.2) +
  geom_line(aes(colour = phenomenon), linewidth = 1) +
  theme_minimal() +
  theme(legend.position = "bottom") -> p

ggsave("figs/layers.pdf", p, width = 8, height = 4)


read.csv("analyses/layers_random.csv") %>%
  select(model_name, dataset_name, layer, accuracy) %>%
  rename(accuracy_out = accuracy) -> random.acc

read.csv("analyses/layers.csv") %>%
  select(model_name, dataset_name, layer, accuracy) %>%
  rename(accuracy_id = accuracy) %>%
  inner_join(random.acc,
            by = c("model_name", "dataset_name", "layer")) %>%
  ggplot(aes(x = accuracy_id, y = accuracy_out)) +
  facet_wrap(~layer) +
  geom_point(aes(colour = dataset_name)) +
  #geom_point(aes(colour = layer)) +
  theme_minimal() +
  theme(legend.position = "none") -> p

ggsave("figs/layer_corr.pdf", p, width = 8, height = 8) 
