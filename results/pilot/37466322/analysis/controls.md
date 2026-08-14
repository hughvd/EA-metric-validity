# Interpreted control results

All four selected probes beat shuffled-label and matched random-direction controls on the held-out Devbunova distribution. The primary logistic last-token probe achieved 0.985 validation accuracy versus 0.503 mean shuffled-label accuracy (selectivity 0.482), with AUROC 0.998 versus a random-direction 95th percentile of 0.719. Format-transplant AUROC was 1.000.

These controls establish that the probe learned reproducible structure in the controlled training data. They do not establish cross-source construct validity: primary-probe AUROC fell to 0.401 on the separate analysis sources, and its pooled strong-channel correlation was −0.031.

See `../controls.md` for the machine-generated values and `layer_sweep.csv` for all captured layers.
