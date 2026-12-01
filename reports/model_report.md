# Severity model report

Question: given the circumstances of a collision, how likely is it to be fatal or serious?

- Training data: 402,548 collisions, 2020 to 2023
- Test data: 100,927 collisions from 2024 (never seen in training)
- Share of test collisions that were fatal or serious (the base rate): 24.8%

| Model | ROC-AUC | Average precision | Precision at 0.5 | Recall at 0.5 | KSI rate in riskiest 10% |
|---|---|---|---|---|---|
| Base rate (no model) | 0.500 | 0.248 | - | - | 24.8% |
| Logistic regression | 0.674 | 0.405 | 0.353 | 0.618 | 49.3% |
| Gradient-boosted trees | 0.694 | 0.433 | 0.361 | 0.652 | 53.0% |

## Most important features (gradient-boosted model)

| Feature | Drop in ROC-AUC when shuffled |
|---|---|
| Motorcycle involved | 0.0580 |
| Police force | 0.0513 |
| Pedestrian involved | 0.0336 |
| Pedal cycle involved | 0.0284 |
| Number of vehicles | 0.0256 |
| Speed limit | 0.0142 |
| Road type | 0.0104 |
| Hour of day | 0.0053 |
| Urban or rural | 0.0051 |
| Light conditions | 0.0035 |
