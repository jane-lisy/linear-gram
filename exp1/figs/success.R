library(tidyverse)
library(paletteer)
source("src/utils.R")

metric.labels <- c(success_rate = "Success Rate", mean_acc = "Accuracy (global)", cond_acc = "Accuracy (conditioned on success)")

read.csv("exp1/results/summary.csv") %>%
  group_by(model) %>%
  mutate(success = ifelse(success == "True", 1, 0)) %>%
  summarize(success_rate = mean(success),
            mean_acc = mean(acc_score)) -> uncond.dat

read.csv("exp1/results/summary.csv") %>%
  filter(success == "True") %>%
  group_by(model) %>%
  summarize(cond_acc = mean(acc_score)) -> cond.dat

left_join(uncond.dat, cond.dat, by = "model") %>%
  pivot_longer(cols = c(success_rate, mean_acc, cond_acc), names_to = "metric", values_to = "value") %>%
  mutate(value = value * 100) %>%
  left_join(model.info, by = "model") %>%
  mutate(model = factor(model, levels = model.order)) %>%
  mutate(metric = factor(metric, levels = names(metric.labels),
                         labels = metric.labels)) %>%
  ggplot(aes(x = model, y = value, fill = family)) +
  facet_wrap(~ metric, nrow = 1) +
  geom_bar(stat = "identity", position = "dodge") +
  geom_text(aes(y = 2, label = model),
            hjust = 0, size = 2, colour = "grey10", angle = 90) +
  ylim(0, 100) +
  theme_minimal() +
  scale_fill_paletteer_d("NatParksPalettes::Triglav") +
  theme(axis.text.x = element_blank(),
        legend.position = "bottom") +
  labs(x = "Model", y = "Percentage", fill = "Model Family") -> p

ggsave("exp1/figs/success.pdf", plot = p, width = 9, height = 3)

# print correlation between log10(parameters) and each metric

left_join(uncond.dat, cond.dat, by = "model") %>%
  left_join(model.info, by = "model") -> dat

print(cor.test(log10(dat$params), dat$success_rate))
print(cor.test(log10(dat$params), dat$mean_acc))
print(cor.test(log10(dat$params), dat$cond_acc))
