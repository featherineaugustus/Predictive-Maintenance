# Predictive Maintenance

A case study in predictive maintenance (PdM) on process-chamber sensor data: an XGBoost classifier that flags sensor readings taken close to an out-of-control monitor measurement.

## Contents

| File | Description |
|------|-------------|
| [main.ipynb](main.ipynb) | Data preparation, labelling, training and evaluation |
| [Predictive Maintenance.pptx](Predictive%20Maintenance.pptx) | Background on PdM, and a proposed design using time-series foundation models (Chronos) with LLaMA summarisation |

The notebook implements only the XGBoost baseline. The Chronos, RAG and agent workflow in the slides is a proposal and is not implemented here.

## Data

The data is **not included** in this repository (`*.csv` is git-ignored). Place these files in `InterviewPdMUseCase/` next to the notebook:

| File | Columns used |
|------|--------------|
| `raw_sensor_readings.csv` | `lot_id`, `parameter`, `value`, `recipe_id`, `step_id`, `sum_dtts` |
| `monitor_parameters.csv` | `sample_date`, `value`, `sigma`, `ucl`, `lcl`, `sigma_ucl`, `sigma_lcl` |
| `pm_time.csv` | `timestamp`, `date` |

`raw_sensor_readings.csv` and `monitor_parameters.csv` must also have an `Unnamed: 0` index column or the notebook needs adjusting (it is required for the sensor file and optional for the monitor file).

## Setup

The notebook was last run with Python 3.11.

```bash
pip install -r requirements.txt
jupyter notebook main.ipynb
```

## Method

1. **Filter:** keep `STEP_MEAN` parameters at `step_id` 10 for the selected recipes (C0, C1, C3, C4).
2. **Aggregate:** pivot to one row per lot and timestamp, one column per sensor.
3. **Label:** a monitor sample is out of control if its value or sigma is outside its limits. Each sensor row takes the label of the nearest monitor sample within 6 hours (before or after); unmatched rows are dropped.
4. **Feature:** add whole days since the last preventive maintenance.
5. **Split:** by time and event. The last event is held out whole for testing.
6. **Model:** grid-search a scaler + XGBoost pipeline, with positives up-weighted. Settings are chosen by average precision on one forward-chaining fold (fit on earlier data, validate on the second-to-last event).

## Results

The notebook has **not been rerun** since the split and cross-validation changed, so there are no current results and the outputs after the split are cleared.

The earlier version reported ROC-AUC 0.986 and balanced accuracy 0.971, with 303 false positives against 5 true positives. Those figures very likely included train/test leakage and should not be relied on. Expect the new scores to differ and probably be lower.

## Limitations

- **Very few events.** Only 3 of 268 monitor samples were out of control: roughly one each for fitting, validation and testing. Any score is highly uncertain.
- **Detection, not forecasting.** Labels come from samples up to 6 hours before or after a reading, so no warning lead time is measured.
- **Feature importance is not causal.**

## Next steps

- Collect more out-of-control events.
- Define the label as "event within the next N hours" if early warning is the goal.
- Report false alarms per day, and compare with a simple control-limit baseline on the sensors.
- Choose the decision threshold on validation data.
