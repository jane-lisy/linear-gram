source("src/utils.R")
library(ggpattern)

cond.levels = c("within", "eng-cross")
cond.labels = c("Within", "Eng -> Non-eng")

read.csv("summary/languages.csv") %>%
  mutate(success = as.logical(success)) %>%
  group_by(condition, model, language) %>%
  summarize(success = 100* mean(success)) %>%
  mutate(condition = factor(
    condition, cond.levels, cond.labels)) %>%
  ungroup() -> dat

dat %>%
  group_by(language) %>%
  summarize(success = mean(success)) %>%
  arrange(success) %>%
  pull(language) -> lang.order

dat %>%
  mutate(language = factor(language, lang.order)) -> dat

ggplot(dat, aes(x = condition, y = success)) +
  facet_wrap(~model, nrow = 1) +
  geom_bar(aes(fill = condition),
           #pattern_alpha = 0.4,
           stat = "summary", fun = "mean", position = "dodge",
           colour = "grey20") +
           # position = position_dodge(width = 0.9)) +
  geom_line(aes(group = language), colour = "grey30",
            position = position_dodge(width = 0.7)) +
  geom_point(aes(group = language, shape = language, fill = model),
             position = position_dodge(width = 0.7),
             size = 3) + #, fill = "grey50") +
  labs(x = "Condition (Within-language vs. Generalization from English)",
       y = "Success rate across probes (%)") +
  scale_shape_manual(values = c(21:25)) +
  scale_fill_manual(values = 
    c("#F4EFE6", "#bdbbb6",
      "#EC8FA3FF", "#FCBA65FF",
      "#FAECCFFF", "#8D7F99FF", "#8C9D57FF")) +
  guides(fill = guide_legend(
         override.aes = list(
         shape = 15, size = 5))) +
  theme_minimal() +
  theme(axis.text.x = element_blank(),
        strip.text = element_blank()) -> p

ggsave("figs/languages.pdf", p, width = 8, height = 3.5)


read.csv("summary/languages.csv") %>%
  mutate(success = as.logical(success)) %>%
  mutate(condition = factor(
    condition, cond.levels, c("within", "eng"))) %>%
  select(condition, eval_dataset, model, accuracy, success, language) %>%
  pivot_wider(names_from = condition, values_from = c(accuracy, success)) %>%
  filter(success_within) %>%
  # pivot longer
  pivot_longer(cols = c(accuracy_within, accuracy_eng),
               names_to = "condition", values_to = "accuracy") %>%
  mutate(condition = factor(
    condition, c("accuracy_within", "accuracy_eng"),
    cond.labels)) %>%
  group_by(condition, model, language) %>%
  summarize(mean_acc = mean(accuracy),
            sd_acc = sd(accuracy),
            n = n()) %>%
  mutate(se_acc = sd_acc/sqrt(n)) %>%
  mutate(lower = mean_acc - 1.96*se_acc,
         upper = mean_acc + 1.96*se_acc) %>%
  ggplot(aes(x = model, y = mean_acc,
             colour = model, group = condition)) +
  facet_wrap(~language, nrow = 1) +
  #geom_point(size = 1, position = position_dodge(0.8)) +
  geom_pointrange(aes(ymin = lower, ymax = upper),
                  position = position_dodge(0.8)) +
  theme_minimal() +
  theme(axis.text.x = element_blank())-> p

ggsave("figs/languages_accuracy.pdf", p, width = 8, height = 3.5)