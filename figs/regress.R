source("src/utils.R")

cond.levels <- c("orig", "tilt", "tilt_one", "control")
cond.labels <- c("Original", "Tilt-all", "Tilt-one", "Control")

read.csv("summary/regress.csv") %>%
  mutate(success = as.logical(success)) %>%
  group_by(model, condition) %>%
  summarize(success = 100*mean(success),
            accuracy = 100*mean(accuracy)) %>%
  mutate(condition = factor(
         condition,
         levels = cond.levels,
         labels = cond.labels)) %>%
  left_join(model.info, by = "model") %>%
  mutate(model = factor(model, levels = model.order)) %>%
  ggplot(aes(x = condition, y = success)) +
  geom_bar(stat = "summary", fun = "mean",
           position = position_dodge(width = 0.9),
           fill = "#F4EFE6", colour = "grey40") +
  geom_point(aes(colour = family, group = model),
             position = position_dodge(0.9)) +
  theme_minimal() +
  scale_colour_paletteer_d("NatParksPalettes::Halekala") +
  labs(x = "Condition",
       y = "Success rate across probes (%)",
       colour = "Model family") +
  ylim(0, 100) +
  guides(colour = guide_legend(
         override.aes = list(
         shape = 15, size = 5))) -> p

ggsave("figs/regress.pdf", width = 4, height = 3)

# filter for models with top 3 accuracy and bottom 3 accuracy
read.csv("summary/probability.csv") %>%
  filter(condition == "original") %>%
  group_by(model) %>%
  summarize(accuracy = mean(accuracy)) -> dat.model.select

dat.model.select %>%
  arrange(accuracy) %>%
  pull(model) -> model.rank

top3 <- model.rank[(length(model.rank)-2):length(model.rank)]
bottom3 <- model.rank[1:3]

read.csv("summary/regress.csv") %>%
  filter(model %in% c(top3, bottom3)) %>%
  select(model, dataset_name, condition, accuracy) %>%
  pivot_wider(names_from = condition, values_from = accuracy) %>%
  mutate(model = factor(model, levels = c(top3, bottom3))) -> dat

# print correlation between original and counterfactual accuracy
dat %>%
  group_by(model) %>%
  summarize(cor = cor(orig, tilt_one)) %>%
  print()

dat %>%
  ggplot(aes(x = orig, y = tilt_one, group = model)) +
  geom_point(aes(colour = model), size = 1) +
  geom_smooth(aes(colour = model, fill = model),
              method = "lm", linewidth = 0.5) +
  geom_abline(slope = 1, intercept = 0, linetype = "dashed") +
  theme_bw() +
  lims(x = c(0.3, 1), y = c(0.3, 1)) +
  scale_colour_manual(values = c("#3D5941", "#778868", "#B5B991",
                      "#EDBB8A", "#DE8A5A", "#CA562C")) +
  scale_fill_manual(values = c("#3D5941", "#778868", "#B5B991",
                    "#EDBB8A", "#DE8A5A", "#CA562C")) +
  guides(colour = guide_legend(
         override.aes = list(
         shape = 15, size = 5, alpha = 1)),
         fill = guide_legend(
         override.aes = list(
         shape = 15, size = 5, alpha = 1))) +
  labs(x = "Original", y = "Tilt-one",
       colour = "Model", fill = "Model") -> p

ggsave("figs/regress_corr.pdf", width = 5, height = 3)
