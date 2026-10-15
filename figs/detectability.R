source("src/utils.R")

# one-to-one detectability
read.csv("summary/detectability.csv") %>%
  mutate(success = 100*success) %>%
  left_join(model.info, by = "model") %>%
  mutate(model = factor(model, model.order),
         region = factor(region, region.levels, region.labels)) %>%
  mutate(detect_sig = factor(detect_sig,
         levels = c("False", "True", ""),
         labels = c("p > 0.05", "p < 0.05", ""))) -> dat

dat %>%
  ggplot(aes(x = region, y = success)) +
  facet_wrap(~probe, nrow = 1) +
  geom_bar(stat = "summary", fun = "mean",
           position = position_dodge(0.9),
           fill = "#F4EFE6", colour = "grey40") +
  geom_point(aes(colour = family,
             group = model, shape = detect_sig),
             position = position_dodge(0.9), size = 1.5,
             fill = "white") +
  theme_minimal() +
  scale_shape_manual(values = c(21, 8, 16)) +
  scale_colour_paletteer_d("NatParksPalettes::Halekala") +
  labs(x = "Region",
       y = "Success rate across probes (%)",
       colour = "Model family",
       shape = ">5% success?") +
  ylim(0, 100) +
  guides(colour = guide_legend(
         override.aes = list(
         shape = 15, size = 5))) -> p

ggsave("figs/detectability.pdf", width = 5, height = 3)
