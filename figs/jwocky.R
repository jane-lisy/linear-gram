source("src/utils.R")
library(glue)

cond.levels <- c("oo", "jo")
cond.labels <- c("O → O", "J → O")

model.colours <- c("#EC8FA3FF", "#FCBA65FF", "#FAECCFFF", "#8D7F99FF", "#8C9D57FF")

read.csv("summary/dataset_jwocky.csv") %>%
  filter(eval_cond == "o") %>%
  mutate(condition = ifelse(fit_cond == "o", "oo", "jo")) %>%
  select(-fit_cond, -eval_cond, -success) %>%
  pivot_wider(names_from = c("condition"), values_from = c("accuracy")) %>%
  ggplot(aes(x = oo, y = jo, colour = model, fill = model)) +
  facet_wrap(~model, nrow = 1) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed", colour = "grey") +
  geom_point(size = 0.5, alpha = 0.5) +
  geom_smooth(method = "lm", size = 0.1) +
  theme_bw() +
  scale_colour_manual(values = model.colours) +
  scale_fill_manual(values = model.colours) +
  labs(x = "Accuracy on O → O", y = "Accuracy on J → O") +
  xlim(0, 1) +
  ylim(0, 1) +
  theme(legend.position = "none") -> p

ggsave("figs/jwocky_corr.pdf", p, width = 9, height = 2.5)


read.csv("summary/detectability_jwocky.csv") %>%
  mutate(condition = glue("{fit_cond} → {eval_cond}"),
         condition = toupper(condition)) %>%
  mutate(success = 100*success) %>%
  ggplot(aes(x = condition, y = success, fill = model)) +#, colour = model)) +
  geom_bar(stat = "summary", fun = "mean",
           position = position_dodge(0.9),
           fill = "#F4EFE6", colour = "grey40") +
  geom_point(aes(group = model),
             position = position_dodge(0.9),
             size = 1.5, shape = 21) +
  theme_minimal() +
  scale_fill_manual(values = model.colours) +
  #scale_color_manual(values = model.colours) +
  labs(x = "Condition", y = "Success rate across probes (%)", colour = "Model") +
  ylim(0, 100) -> p
  #guides(colour = guide_legend(
  #       override.aes = list(
  #       shape = 15, size = 5))) -> p

ggsave("figs/jwocky_detectability.pdf", p, width = 4, height = 3)


read.csv("summary/dataset_jwocky.csv") %>%
  filter(model == "OLMo-2-1124-7B") %>%
  mutate(condition = ifelse(fit_cond == "o", "oo", "jo")) %>%
  select(-fit_cond, -eval_cond, -success) %>%
  mutate(fit_dataset = factor(fit_dataset, levels = blimp.dataset.levels),
         eval_dataset = factor(eval_dataset, levels = blimp.dataset.levels)) %>%
  mutate(value = 100*accuracy) %>%
  heatmap_blimp_base() +
  facet_wrap(~condition, nrow = 1) +
  scale_fill_distiller(palette = "RdBu", limits = c(0, 100), direction = 1) +
  labs(fill = "Accuracy") +
  theme(axis.text = element_blank()) -> p

ggsave("figs/jwocky_heatmap.pdf", p, width = 8, height = 4)
