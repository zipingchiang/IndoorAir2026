1. Purpose and scope

This script reproduces the cumulative excess CO2 forecasting, empirical
applicability-domain (AD) diagnostics, selective prediction, supervisory
decision comparisons and retrospective ventilation sensitivity analyses
for Kinmen Shangyi Airport. It also evaluates daily meteorological context.

2. Required inputs and data sources

Place these files together in a working directory:
  indoorair2026_R1.py       Analysis script
  Indoor_Air_2026.csv       Annual monitoring and operational dataset
  467110-2025-06.zip        Daily meteorological archive (12 monthly CSVs)
  README.txt                This document

The CO2 dataset covers 1 June 2025 to 31 May 2026, 08:00–18:00 daily at
30-min intervals: 365 days, 21 observations per day, 7,665 records.
CO2 concentrations are in ppm. The airport administration supplied
scheduled timetables, realized cancellations and daily passenger counts.
Scheduled-window counts are based on a fixed 48-flight daily template.

Required CSV fields (case-sensitive):
  timestamp
  indoor_co2_ppm, outdoor_co2_ppm
  daily_arrival_passengers, daily_departure_passengers
  daily_total_passengers_arr_plus_dep, daily_service_disruption_flag
  scheduled_flights_prev30, scheduled_flights_next30
  scheduled_flights_prev60, scheduled_flights_next60
  est_departure_passengers_prev30, est_departure_passengers_next30
  est_departure_passengers_prev60, est_departure_passengers_next60
Optional template_allocation_coverage_ratio is used only for retrospective
feature-set comparison. Existing precomputed integral columns, if present,
are checked against recomputed values. 

Weather source: Taiwan Central Weather Administration (CWA), CODiS,
Kinmen station 467110: https://codis.cwa.gov.tw/StationData
The archive must contain monthly files named 467110-YYYY-MM.csv, with
English field names in the second row. The program reconstructs dates
from the filename and ObsTime. It rejects duplicate weather dates and
requires exact agreement between weather and CO2 monitoring date sets.
Fields include station pressure, mean/max/min temperature, mean relative
humidity, mean wind speed, maximum gust, gust time, precipitation,
precipitation hours, sunshine, satellite cloud amount and mean visibility.
Trace rain (T) counts as a rain day and is assigned zero only for numeric
rainfall amount summaries. Missing visibility is not imputed. In the
supplied run, 152 of 365 days have valid visibility and 53 days have
trace rain.

3. Execution environment and commands

Python 3 with NumPy (>=2.0, required for np.trapezoid), pandas,
scikit-learn and matplotlib. All other imports are Python standard-library
modules. No GPU, generative AI API or network connection is required for
analysis once the dependencies and inputs are available.

Suggested setup (a compatible environment, not a verified version lock):
  python -m pip install "numpy>=2.0" pandas scikit-learn matplotlib

Record actual package versions for reproducibility:
  python --version
  python -m pip show numpy pandas scikit-learn matplotlib

Run from the working directory (Windows/Anaconda Prompt/Linux/macOS):
  python indoorair2026_R1.py --input Indoor_Air_2026.csv --weather 467110-2025-06.zip --outdir Indoor_Air_2026_R1_outputs

Google Colab (upload the three input files to /content first):
  !python indoorair2026_R1.py --input Indoor_Air_2026.csv --weather 467110-2025-06.zip --outdir Indoor_Air_2026_R1_outputs


4. Analysis workflow and configuration

load_and_prepare() checks required fields, parses and sorts timestamps,
recomputes indoor minus outdoor CO2 and nonnegative excess CO2:
  delta_C(t) = max(C_in(t) - C_out(t), 0).
Historical and future 1-, 2- and 3-h integrals are computed using the
trapezoidal rule (step = 0.5 h, unit ppm h). Lags and integration windows
never cross calendar-day boundaries. Complete eligible feature/target
records are selected for supervised analyses.

chronological_day_split() preserves the original whole-day partitions:
  Train       2025-06-01 to 2026-02-10   255 days   3315 eligible 2-h records
  Validation  2026-02-11 to 2026-04-05    54 days    702 eligible 2-h records
  Test        2026-04-06 to 2026-05-31    56 days    728 eligible 2-h records
  Total                                 365 days   4745 eligible 2-h records
No random shuffling or hyperparameter selection using validation/test
outcomes. Validation reports intermediate chronological performance and
OOD diagnostics; thresholds, models and AD reference are fitted on
training data. Other horizons have different eligible record counts.

training_thresholds() uses historical 2-h excess integrals in the eligible
training set. The code labels warning/severe/critical correspond to the
revised manuscript's elevated/high/very high (95th/97.5th/99th percentiles).
Observed future high exposure uses the observed future integral >= the
training-derived high threshold. These are empirical operational states,
not health or regulatory thresholds.

feature_sets(), make_models(), evaluate_horizons(): the primary model uses
21 features: current indoor/outdoor/excess CO2, two within-day 30-min lags
of each, historical 1-/2-h absolute and excess integrals, four cyclic time
terms (hour and weekday sine/cosine), and four scheduled-flight counts
(previous/next 30/60 min). Passenger estimates, realized daily totals and
disruption flags enter only retrospective alternative feature sets.
The primary target is future 2-h cumulative excess CO2. Other horizons
and a 2-h absolute indoor CO2 endpoint are secondary analyses.

Fixed model settings:
  GradientBoosting: 300 estimators, learning rate 0.03, depth 3,
                    subsample 0.9, squared-error loss.
  RandomForest:    350 trees, max_features=0.8, min_samples_leaf=2.
  Random seed:     42 for the ensembles and matched-random comparator.
  StationaryExcess: persistence baseline, H * delta_C(t).
  RidgeRegression: StandardScaler + Ridge(alpha=1.0), range-holdout only;
                   scaler fitted on restricted training rows; no clipping.

metrics() reports R2, RMSE, MAE and bias (prediction minus observation).
NRMSE = RMSE / mean observed exposure; MAE skill = 1 - MAE_model /
MAE_persistence, using identical evaluation rows. Negative skill means
worse performance than persistence. Importance is training impurity
decrease (not causal importance); correlated features may share importance.

applicability_domain(), domain_performance(), reviewer_ood_and_importance():
AD combines training marginal 1st–99th percentile bounds and standardized
5-nearest-neighbor mean distance, normalized by the 95th percentile of
training leave-one-out distances. A record is in-domain if range_score
<= 1e-12 and local_score <= 1. Training AD is evaluated leave-one-out.
Zero-width feature ranges are skipped in the range score. The continuous
support score equals local_score for range_score <= 1e-12, otherwise
max(local_score, 1 + range_score). Smaller scores indicate stronger
support. The nine sensitivity settings combine marginal bounds
0.5–99.5%, 1–99%, 2.5–97.5% with local quantiles 90%, 95%, 97.5%.

range_holdout_test(): separately restrict training to the lower range of
historical 2-h excess or current indoor CO2, using the eligible training
75th percentile as cutoff. GB, RF and standardized Ridge are evaluated on
identical in-range and above-cutoff chronological test subsets. EDR is
out-of-range RMSE / in-range RMSE. These are controlled range-holdout
stress tests, distinct from the full-training high-exposure comparison.

selective_prediction_risk_coverage(): ranks by support score (not observed
error) at requested coverage 100, 95, 90, 80, 70, 60 and 50%; evaluates
retained RMSE and retained high-exposure fraction, plus the fixed AD gate.
Lower retained RMSE may reflect exclusion of difficult high-exposure rows.

supervisory_policy_analysis(), severe_day_event_robustness(),
applicability_domain_sensitivity_analysis(), reviewer_policy_comparison():
forecast_only escalates if the forecast reaches the high threshold;
measured_plus_forecast also escalates on historical 2-h exposure reaching
that threshold; reliability_aware additionally defers otherwise-normal
OOD records. Defer is referral for review, not a successful forecast or
an executed intervention. High-exposure days and episodes are evaluated
separately; contiguous episodes are within-day 30-min sequences.
Matched-deferral alternatives hold escalation and the AD deferral count
fixed per model, then rank otherwise-normal records by historical 2-h
excess, forecast, current excess or current indoor CO2. The random
comparator uses 200 replicates. Rankings do not use observed outcomes,
but the test-set deferral budget is retrospective, not a deployable rule.
Contiguous within-day deferral runs represent potential management burden.
Relative loss = C_HN*N_HN + C_D*N_D + C_E*N_E; N_HN counts high-normal
records, N_E counts non-high escalations, and N_D counts deferral records
or runs. Costs: C_HN = 1,5,10,25,50,100; C_D = 1; C_E = 1,5,10.
These are hypothetical relative costs, not measured monetary losses.

r1_weather_analysis(), manuscript_weather_statistics(): date-level
summaries overall, by split, month and historical high-exposure day;
full-suspension and high-test-event context; test-record performance by
month, rain, RH >=90%, high exposure, AD and month x AD. A historical
high-exposure day is defined by the daily maximum historical 2-h integral,
not by the future high-exposure label at an eligible prediction time.
Weather comparisons are descriptive and do not establish causality or
fully separate seasonality from temporal shift.

ventilation_sensitivity_analysis(), simulate_ventilation_event():
retrospective scenarios at ACH = 0.4, 0.6, 0.8 per hour. The first historical
high-exposure trigger is selected within each eligible day. An effective
source (ppm/h) is inferred from observed finite differences under the
reference ACH = 0.4/h. Explicit Euler step = 0.5 h, trapezoidal integration
of following 2-h excess.

5. Mapping to the revised manuscript

All computational outputs are saved in the `Indoor_Air_2026_R1_outputs/`
directory. The numerical identifiers in the output filenames differ
from the table and figure numbers in the revised manuscript.

 Tables

 Table 1. Study site and instrument specifications
   Source: Field measurements and instrument documentation.

 Table 2. Daily meteorological characteristics
   `raw_outputs/r1_weather_descriptive_statistics.csv`
   `raw_outputs/r1_weather_group_counts.csv`

 Table 3. Predictive performance, applicability domain and rangeholdout analysis
   `manuscript_table_1_prediction_reliability.csv`

 Table 4. Supervisory decision performance
   `manuscript_table_2_supervisory_policy.csv`

 Table 5. Ventilation sensitivity analysis
   `manuscript_table_3_ventilation_sensitivity.csv`

 Figures

 Figure 1. Research workflow and supervisory decision framework
  manuscript_fig_0_research_workflow.png

 Figure 2. Airport floor plan and monitoring locations
  Source: Official airport floor plan with a scale bar based on on-site measurements.

 Figure 3. Predictive performance and extrapolation limitations
   `manuscript_fig_1_reliability_degradation.png`

 Figure 4. Applicability domain and selective prediction
   `manuscript_fig_2_risk_coverage.png`

 Figure 5. Supervisory decisions and operational tradeoffs
   `manuscript_fig_3_supervisory_policy.png`

All four computational figures are generated at 600 dpi.
Detailed computational results are available in the `raw_outputs/`
subdirectory. Selected results are incorporated into the revised
manuscript with appropriate rounding and terminology.
