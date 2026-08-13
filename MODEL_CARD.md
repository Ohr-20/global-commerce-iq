# Model Card

## Components

### Customer inactivity benchmark

The model estimates 90-day inactivity as one minus the probability of a repeat purchase. Features are taken from the first observed order and exclude customer identifiers, reported total-order counts, order outcomes, and arithmetic profit fields. Logistic regression and histogram gradient boosting are compared on chronological validation and test periods.

Because nearly every synthetic customer appears once, this component is an explicit benchmark. It is displayed with a limitation warning and must not drive automated retention treatment.

### Demand forecast

Weekly order demand is aggregated by country and category. Lagged demand, rolling means, seasonality, discount, rating, country, and category features feed a histogram gradient-boosting regressor. Evaluation compares it with a four-week seasonal-lag baseline using MAE, RMSE, WAPE, and forecast bias.

### Decision engine

Transparent statistical rules identify high-revenue/low-margin segments, discount exposure, return and rating concerns, slow fulfillment lanes, and elevated synthetic risk scores. Each recommendation includes evidence, estimated exposure, an action, and a confidence label.

## Evaluation and governance

- All splits are chronological.
- No raw records or personal-looking synthetic names are deployed.
- The application uses precomputed aggregate artifacts.
- Metrics are written to `models/metrics.json` after each pipeline run.
- Results demonstrate engineering methodology and are not production-calibrated business advice.

