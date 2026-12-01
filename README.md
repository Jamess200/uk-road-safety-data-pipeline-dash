# UK Road Safety Data Pipeline

An end-to-end project on the UK Department for Transport (DfT) **road safety data for 2020 to 2024**:
503,475 collisions, 920,692 vehicles and 640,522 casualties.

It takes the raw government CSVs through profiling, cleaning, validation, analysis and a
severity model, and ends in an interactive dashboard.

![Dashboard](reports/figures/dashboard.png)

---

## What it does

| Stage | Script | Output |
|---|---|---|
| 1. Profile the raw files | `scripts/premerge_inspect.py` | Integrity report in `data/processed/_profile/` |
| 2. Clean and merge | `scripts/load_merge.py` | Three analysis-ready Parquet tables in `data/processed/` |
| 3. Validate | `scripts/validate_processed.py` | [`reports/validation_report.md`](reports/validation_report.md) |
| 4. Explore | `scripts/eda.py` | [`reports/eda_summary.md`](reports/eda_summary.md) and charts |
| 5. Model | `scripts/model_severity.py` | [`reports/model_report.md`](reports/model_report.md) and charts |
| 6. Dashboard | `app/dashboard.py` | Streamlit app with filters |

Every number and chart in this README is produced by those scripts from the real data.

---

## Findings

Across the five years, **23.3% of reported collisions were fatal or serious**.

**Collisions per year.** Totals rose after 2020 and have eased since 2022.

![Collisions per year by severity](reports/figures/collisions_per_year_by_severity.png)

**Speed limit.** The fatal-or-serious share climbs from 18% on 20 mph roads to 34% on 60 mph roads,
88% of which are rural single carriageways. On 70 mph roads it is 24%.

![Fatal or serious share by speed limit](reports/figures/ksi_share_by_speed_limit.png)

**Road users.** A third of motorcyclist casualties (33%) and 30% of pedestrian casualties are killed
or seriously injured, against 14% of car occupants.

![Killed or seriously injured share by road user](reports/figures/ksi_share_by_road_user.png)

**Time of week.** Collisions peak on weekdays around 08:00 and from 15:00 to 18:00. The single
busiest hour is Friday at 15:00.

![Collisions by hour and day](reports/figures/collisions_by_hour_and_day.png)

Other results, including light conditions and urban against rural roads, are in
[`reports/eda_summary.md`](reports/eda_summary.md).

---

## Severity model

**Question:** given the circumstances of a collision, how likely is it to be fatal or serious?

- **Features:** road and environment (speed limit, road type, junction, light, weather, surface, area),
  timing, police force, and who was involved (pedestrian, motorcycle, pedal cycle, goods vehicle, bus).
  Nothing derived from the injury outcome is used.
- **Test:** out-of-time. The models train on 2020 to 2023 and are scored on 2024, which they never see.
- **Imbalance:** handled with class weights, with no resampling.

| Model | ROC-AUC | Average precision | KSI rate in the riskiest 10% |
|---|---|---|---|
| Base rate (no model) | 0.500 | 0.248 | 24.8% |
| Logistic regression | 0.674 | 0.405 | 49.3% |
| Gradient-boosted trees | 0.694 | 0.433 | 53.0% |

The scores are modest. Much of what decides severity, such as impact speed, is not in the data.
The model is still useful for ranking. Among the 10% of 2024
collisions it rated riskiest, 53% were fatal or serious, about twice the base rate.

![ROC and precision-recall curves](reports/figures/model_roc_pr.png)

The features it relies on most are, in order: whether a motorcycle was involved, the police force,
whether a pedestrian or pedal cycle was involved, the number of vehicles and the speed limit.

![Feature importance](reports/figures/model_feature_importance.png)

---

## Data quality

`scripts/validate_processed.py` runs 19 checks on the processed tables and exits with an error if any
fail: unique keys, every vehicle and casualty linked to a collision, vehicle and casualty counts that
match their collision, collision severity equal to its most severe casualty, legal speed limits,
coordinates inside the UK, valid dates, and no missing-value codes left behind. All 19 pass.

**A bug the checks caught.** An earlier version of the cleaning step treated 97, 98, 99, 997, 998 and
999 as "missing" in every integer column. In this dataset only -1 means missing. The wider rule
blanked real values: police force 99 (every collision in Scotland, 20,262 of them), engine sizes of 998 and
999 cc (50,574 vehicles), real ages and road numbers, and a few reference numbers used as join keys.
The rule now converts only -1, and never touches key columns.

---

## Limitations

- **Recorded severity is not fully consistent.** 262,156 of the 503,475 collisions were recorded
  with injury-based reporting systems, which classify severity differently from the older method.
  The DfT publishes adjusted severity figures for this reason. This project uses the recorded severity,
  so part of the importance of "police force" in the model reflects how severity is recorded.
- **Shares, not risk.** There is no traffic-volume data here, so the charts show what share of
  collisions were severe. They do not show the risk per mile travelled.
- **Reported collisions only.** The data covers personal-injury collisions reported to the police.

---

## Data

The data is the DfT's open road safety dataset, from the
[Road Safety Data page on GOV.UK](https://www.gov.uk/government/statistics/road-safety-data)
(Open Government Licence). Download the three "last 5 years" files and place them here:

```
data/raw/dft_road_safety_last_5_years/
    Collisions.csv
    Vehicles.csv
    Casualties.csv
```

The data is not committed to the repository. Set `UK_RS_DATA_DIR` to use a different folder.

---

## Running it

```bash
python -m venv .venv

# Windows
.\.venv\Scripts\Activate.ps1

pip install -r requirements.txt

python scripts/premerge_inspect.py     # 1. profile the raw CSVs
python scripts/load_merge.py           # 2. clean and merge to Parquet
python scripts/validate_processed.py   # 3. validate the processed tables
python scripts/eda.py                  # 4. charts and summary
python scripts/model_severity.py       # 5. severity model
streamlit run app/dashboard.py         # 6. dashboard
```

`premerge_inspect.py` accepts `--nrows 300000` for a quick pass on a sample.

---

## Project structure

```
uk-road-safety-data-pipeline-dash/
├─ app/
│  └─ dashboard.py              # Streamlit dashboard
├─ scripts/
│  ├─ common.py                 # paths, STATS19 code labels, loaders
│  ├─ premerge_inspect.py       # raw-data profiling and integrity report
│  ├─ load_merge.py             # clean and merge to Parquet
│  ├─ validate_processed.py     # checks on the processed tables
│  ├─ eda.py                    # charts and summary
│  └─ model_severity.py         # severity model
├─ notebooks/
│  └─ 01_premerge_inspection.ipynb   # the profiling script, run as a notebook
├─ reports/
│  ├─ validation_report.md
│  ├─ eda_summary.md
│  ├─ model_report.md
│  └─ figures/
├─ data/                        # not committed
├─ requirements.txt
└─ README.md
```

---

## License

MIT
