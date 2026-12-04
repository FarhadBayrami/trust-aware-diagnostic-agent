# Trust-aware diagnostic agent

A small, fully reproducible project on one question: **when should a tool-using agent trust the output of its own tools, and when should it retry or abstain?**

The agent classifies real breast-cancer cases with four tools, looks at signals about how far to trust each result, and then either accepts a prediction, retries with a different tool, or abstains. It is compared with three simpler abstention baselines on an IID split and on two distribution shifts. Every run is seeded and every threshold is chosen on a validation set only.

This is a class-sized project. It is **not** a reinforcement-learning or language-model agent, and the results are not clinical evidence. See [Limitations](#limitations).

## Data (real, not synthetic)

Breast Cancer Wisconsin (Diagnostic): 569 real cases (212 malignant, 357 benign) with 30 features computed from digitised images of fine-needle aspirates (Street, Wolberg & Mangasarian, 1993; UCI Machine Learning Repository). scikit-learn ships a copy, so nothing is downloaded. The features are tabular; the project does not use image pixels.

## How the agent works

| Component | What it does |
|---|---|
| Tools | Logistic regression (primary, tried first), SVM, random forest, gradient boosting. Linear and kernel models are tuned by 5-fold CV on the training data. |
| Calibration | Platt scaling of the primary tool and of the tool ensemble, fitted on the validation set. |
| Signals | calibrated confidence of the primary tool, calibrated confidence of the ensemble, disagreement between the four tools (std of their probabilities), novelty (Mahalanobis distance from the training population). |
| Controller (`agent_rules`) | 1) abstain if the case is novel; 2) accept the primary tool if it is confident and the tools agree; 3) otherwise retry with the tool ensemble and accept only if it is confident and the tools agree; 4) otherwise abstain. |
| Decision log | Every decision is written with its route and signals to `results/decision_log_*.jsonl`, so each accept or abstain can be audited. |

Baselines: `accept_all` (never abstain), `confidence_threshold` (calibrated confidence of the primary tool), `conformal` (split-conformal prediction on the primary tool, abstain unless the prediction set is a single class). Thresholds of the confidence and agent policies are chosen on the validation set to maximise coverage subject to a validation selective risk of at most 2%.

## Experiments

* `iid`: stratified 60/20/20 train/validation/test split.
* `shift_texture`: test set = the 40% of cases with the largest *mean texture*; train and validation come from the rest.
* `shift_radius`: same, using *mean radius*.

The shifts are constructed by us, but the cases are real. In the shifted test sets the share of malignant cases changes (0.64 and 0.79 vs. about 0.37 in the IID test sets), so each shift mixes a covariate shift with a change in class prevalence. Every setting is repeated for 30 seeds; the seed changes the split (IID) or the train/validation partition (shifts).

## Results (30 seeds, mean ± sd)

Coverage is the fraction of test cases accepted; selective risk is the error rate among accepted cases; "errors accepted" is the number of wrong accepted predictions out of the primary tool's total errors.

| setting | policy | coverage | selective risk | errors accepted | primary errors caught by abstaining |
|---|---|---|---|---|---|
| iid | accept_all | 1.000 ± 0.000 | 0.024 ± 0.013 | 2.8 of 2.8 | 0.0 of 2.8 |
| iid | confidence_threshold | 0.967 ± 0.039 | 0.015 ± 0.013 | 1.7 of 2.8 | 1.1 of 2.8 |
| iid | conformal | 0.961 ± 0.028 | 0.013 ± 0.011 | 1.4 of 2.8 | 1.3 of 2.8 |
| iid | agent_rules | 0.980 ± 0.023 | 0.018 ± 0.012 | 2.0 of 2.8 | 0.8 of 2.8 |
| shift_texture | accept_all | 1.000 ± 0.000 | 0.053 ± 0.008 | 12.1 of 12.1 | 0.0 of 12.1 |
| shift_texture | confidence_threshold | 0.941 ± 0.048 | 0.034 ± 0.014 | 7.5 of 12.1 | 4.6 of 12.1 |
| shift_texture | conformal | 0.951 ± 0.036 | 0.037 ± 0.012 | 8.0 of 12.1 | 4.1 of 12.1 |
| shift_texture | agent_rules | 0.936 ± 0.073 | 0.034 ± 0.016 | 7.4 of 12.1 | 4.2 of 12.1 |
| shift_radius | accept_all | 1.000 ± 0.000 | 0.055 ± 0.013 | 12.5 of 12.5 | 0.0 of 12.5 |
| shift_radius | confidence_threshold | 0.883 ± 0.060 | 0.019 ± 0.014 | 4.0 of 12.5 | 8.5 of 12.5 |
| shift_radius | conformal | 0.895 ± 0.059 | 0.024 ± 0.021 | 5.2 of 12.5 | 7.4 of 12.5 |
| shift_radius | agent_rules | 0.762 ± 0.268 | 0.025 ± 0.020 | 4.5 of 12.5 | 8.0 of 12.5 |

![risk-coverage curves](results/risk_coverage.png)

Reading the results honestly:

* Every abstention policy lowers selective risk compared with `accept_all` in every setting. For example under `shift_texture` the risk falls from 0.053 to 0.034–0.037, and under `shift_radius` from 0.055 to 0.019–0.025.
* The extra signals of the agent did **not** beat a calibrated confidence threshold here. In the paired comparison (same seed, agent minus confidence threshold) the coverage difference is +0.012 ± 0.030 (IID), -0.005 ± 0.041 (texture shift) and -0.121 ± 0.253 (radius shift); the risk difference is +0.0026, -0.0005 and +0.0055, all well within one standard deviation across seeds.
* Under the radius shift the novelty rule abstains on most cases because almost all large tumours look unusual to the training population, which costs coverage (0.76 ± 0.27 vs 0.88 ± 0.06) without lowering risk. Novelty alone is a poor reason to abstain when the shift is large and the classifier still works.
* The "retry with the ensemble" step does not help under the radius shift: ranking by ensemble confidence gives a higher risk at the same coverage than ranking by the primary tool (right panel, dashed line).
* The 2% risk target chosen on validation data is not met under the texture shift by any policy (0.034–0.037), and conformal prediction loses its marginal guarantee because the data are no longer exchangeable. Thresholds fitted on the validation distribution do not transfer automatically.

## Limitations

* Small, tabular, single-source data (569 cases). The error counts are small (about 3 per IID test set and 12 per shifted test set), so differences between policies are mostly within noise.
* The standard deviations reflect variability from the split or partition on the same 569 cases, not sampling from a larger population.
* The shifts are constructed by sorting on one feature; they are not shifts between hospitals or scanners.
* The agent is a rule-based controller over classical tools. There is no reinforcement learning, no language model and no image data. Extending the same accept / retry / abstain loop to imaging tools (for example segmentation and registration) is future work.
* Thresholds are chosen on a validation set of about 114 cases, which makes them noisy.
* Not a medical device and not clinically validated.

## Reproduce

```bash
pip install -r requirements.txt
python -m pytest -q                      # 9 tests
python run_experiments.py --seeds 30     # writes results/metrics_*.csv, curves, decision logs
python make_report.py                    # writes results/summary.*, risk_coverage.png
```

The full run takes about two minutes on one CPU core.

## Layout

```
trust_agent/data.py       real dataset and the IID / shift splits
trust_agent/tools.py      the four tools, Platt calibration, novelty score
trust_agent/signals.py    confidence, disagreement and novelty signals
trust_agent/policies.py   accept_all, confidence_threshold, conformal, agent_rules
trust_agent/evaluate.py   one experimental run and risk-coverage curves
run_experiments.py        runs all settings and seeds
make_report.py           tables and figure
tests/                    unit tests
results/                  outputs of the run reported above
```

## License

MIT
