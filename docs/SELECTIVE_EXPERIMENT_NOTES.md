# Dependency-aware selective prediction – revised experiment notes

## Design

This is a controlled artificial information-loss experiment using the supplied BankChurners split. It is not evidence of naturally occurring bank-system outages. The four core strategies are: (1) imputation with calibrated confidence rejection, (2) missingness-aware prediction with calibrated confidence rejection, (3) missing-information-amount rejection, and (4) dependency-aware rejection.

All four core strategies use the same RandomForest family. Sigmoid calibration is fitted with cross-validation on the development subset only. Dependency predictive-benefit and correlation-recoverability scores are estimated using the development subset (`Xa`, `ya`) only. The separate validation subset is used to establish nominal score cutoffs. Test labels are used only for final descriptive evaluation; deferred cases are not counted as correct.

## Dependency logic

The dependency-aware score combines the out-of-fold predictive loss associated with masking a behavioral group and one minus a training-only cross-group correlation recoverability proxy. Correlation is only a proxy; it does not prove that a missing value can be reconstructed. The score is exploratory, not causal and not claimed to be novel or universally superior.

Derived information is masked with its source group: `Avg_Trans_Value` and `Trans_Ct_per_Product` with transaction activity; `Spend_to_Limit` with transaction or credit-limit information. `Avg_Open_To_Buy` is algebraically related to `Credit_Limit - Total_Revolving_Bal` in the supplied CSV. A single-field mask is distinguished from masking the whole credit-utilization group.

## Ablation and evaluation

Two component ablations are reported: predictive-benefit-only and recoverability-only. Main outputs include Average Precision, Brier score, calibration diagram, risk–coverage curves, accepted-case error, churn-class coverage, churners referred and total referred. Results are compared at matched 50–100% coverage.

Paired percentile-bootstrap intervals use 1,000 resamples for accepted-case error and paired error differences on common accepted cases. These intervals are conditional on the fixed split and fixed score rankings; they do not replace independent repeated-seed experiments.

## Limitations

The holdout was inspected in earlier project development, so the metrics are supplementary/exploratory rather than an untouched final evaluation. Multiple independent random-seed replications, alternative dependency estimators, further masking severities and validation on naturally missing operational data remain future work. The proposed method should be presented as an exploratory investigation, not a proven performance improvement.
