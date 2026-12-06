# Student Performance Indicator (SPI) - Academic Analytics Project

## Overview

This project analyzes 300 synthetic student records to demonstrate an end-to-end academic data science workflow. It:

- loads and inspects student data;
- cleans duplicate, invalid and missing values;
- explores score distributions and relationships among academic indicators;
- predicts final examination scores with a Random Forest regression model;
- evaluates predictions on a held-out test set;
- demonstrates an illustrative grade-point and SPI calculation; and
- applies a fixed review rule to identify records that may need academic follow-up.

The notebook is implemented in `Student_Performance_Indicator_Field_Project (1).ipynb`. The dataset and grading examples are synthetic and must not be treated as official college records or decisions.

## Project Information

- **Course:** 24DSC35610 - Field Project
- **Department:** Data Science
- **Academic Year:** 2026-2027
- **Primary target:** `final_exam_score`
- **Dataset size:** 300 records

## Environment

Use Python 3 with Jupyter Notebook or VS Code notebooks.

Required packages:

- NumPy
- pandas
- Matplotlib
- Seaborn
- scikit-learn
- ipykernel

Install the packages in the active notebook kernel:

```python
%pip install numpy pandas matplotlib seaborn scikit-learn
```

Restart and rerun the notebook if the kernel packages or variables are changed.

## Dataset

The notebook first looks for `student_performance_demo_dataset.csv` in the notebook directory. If it is not found, it checks the user's Downloads folder.

```python
local_csv = Path("student_performance_demo_dataset.csv")
download_csv = Path.home() / "Downloads" / "student_performance_demo_dataset.csv"
DATA_FILE = local_csv if local_csv.exists() else download_csv

df = pd.read_csv(DATA_FILE)
```

Place the CSV beside the notebook for the most portable setup.

| Column | Description |
|---|---|
| `student_id` | Synthetic student identifier; not used as a model feature |
| `attendance_pct` | Attendance percentage |
| `study_hours_per_day` | Average daily study time |
| `assignment_score` | Assignment score out of 100 |
| `internal_marks` | Internal assessment score out of 100 |
| `previous_exam_score` | Previous examination score out of 100 |
| `final_exam_score` | Final examination score out of 100; regression target |
| `course_credits_demo` | Illustrative course credits |
| `grade_point_demo` | Illustrative grade point |
| `spi_demo` | Illustrative SPI field |
| `performance_status` | Existing synthetic status field |

## Notebook Workflow

Run the cells sequentially from the first code cell.

1. Import NumPy, pandas, plotting libraries and scikit-learn.
2. Locate and load the CSV dataset.
3. Inspect shape, data types, missing values and summary statistics.
4. Copy the source table into `data`.
5. Remove duplicate records.
6. Convert academic fields to numeric values.
7. Remove rows with no known `final_exam_score`.
8. Explore distributions and relationships.
9. Create feature and target matrices.
10. Split data into training and held-out test sets.
11. Fit the imputation and Random Forest pipeline.
12. Calculate held-out predictions and evaluation metrics.
13. Examine prediction errors and residuals.
14. Demonstrate grade points and one-course SPI logic.
15. Apply the academic-review rule and summarize results.

## Data Cleaning

The notebook creates a working copy instead of modifying the original loaded DataFrame:

```python
data = df.copy()
data = data.drop_duplicates()
```

The following fields are converted to numeric values:

- `attendance_pct`
- `study_hours_per_day`
- `assignment_score`
- `internal_marks`
- `previous_exam_score`
- `final_exam_score`

```python
for col in numeric_cols:
    data[col] = pd.to_numeric(data[col], errors="coerce")
```

Invalid conversions become `NaN`. Rows without a final examination score are excluded because supervised regression requires a known target:

```python
data = data.dropna(subset=["final_exam_score"])
```

## Exploratory Data Analysis

The notebook includes:

- summary statistics for academic indicators;
- a histogram and KDE curve for final examination scores;
- a correlation heatmap;
- attendance versus final-score analysis;
- scatter plots with trend lines for study hours, assignment score, internal marks and previous examination score; and
- final-score distributions for the demonstration review-status groups.

The plots describe the synthetic sample. Correlation or a visible trend does not prove causation.

## Regression Model

### Input Features

- `attendance_pct`
- `study_hours_per_day`
- `assignment_score`
- `internal_marks`
- `previous_exam_score`

### Target

- `final_exam_score`

### Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.20, random_state=42
)
```

The split reserves 80% of the data for training and 20% for held-out testing. `random_state=42` makes the split reproducible.

### Random Forest Pipeline

The pipeline performs median imputation and Random Forest regression:

```python
model = Pipeline(steps=[
    ("imputer", SimpleImputer(strategy="median")),
    ("regressor", RandomForestRegressor(
        n_estimators=250,
        random_state=42,
        min_samples_leaf=2
    ))
])

model.fit(X_train, y_train)
predictions = model.predict(X_test)
```

Median imputation replaces missing predictor values using medians learned from the training set. The Random Forest uses 250 decision trees and requires at least two samples in a leaf.

## Evaluation Metrics

### Mean Absolute Error

$$
MAE = \frac{1}{n}\sum_{i=1}^{n}|y_i-\hat{y}_i|
$$

MAE is the average absolute difference between actual and predicted final scores.

### Root Mean Squared Error

$$
RMSE = \sqrt{\frac{1}{n}\sum_{i=1}^{n}(y_i-\hat{y}_i)^2}
$$

RMSE gives larger prediction errors more weight.

### R-squared

$$
R^2 = 1-\frac{\sum(y_i-\hat{y}_i)^2}{\sum(y_i-\bar{y})^2}
$$

R-squared measures held-out target variance explained relative to predicting the test mean.

### Results for the Synthetic Dataset

The stored and previously executed notebook results are:

- **MAE:** 5.75 final-score points
- **RMSE:** 6.97 final-score points
- **R-squared:** 0.687, or 68.7%

MAE indicates that predictions are typically wrong by about 5.75 points. RMSE is higher, indicating that some larger errors are present. R-squared indicates that the model explains about 68.7% of target variance in this fixed synthetic held-out split.

These values are not evidence of real-student performance.

## Prediction Interpretation

The actual-versus-predicted table contains:

- actual final score;
- predicted final score; and
- signed prediction error.

Signed error is:

```text
actual score - predicted score
```

A positive error means the model underpredicted. A negative error means the model overpredicted.

The residual plots check the distribution of prediction errors and whether errors show a systematic pattern across predicted scores:

- residual near zero indicates a small error;
- positive residual means underprediction;
- negative residual means overprediction; and
- a visible pattern may indicate model limitations.

## Illustrative SPI Calculation

A credit-weighted semester SPI is normally calculated as:

$$
SPI = \frac{\sum(Course\ Credit \times Grade\ Point)}{\sum(Course\ Credits)}
$$

The notebook demonstrates a percentage-to-grade-point mapping:

| Percentage | Grade point |
|---|---:|
| 90 or above | 10 |
| 80-89 | 9 |
| 70-79 | 8 |
| 60-69 | 7 |
| 50-59 | 6 |
| 40-49 | 5 |
| Below 40 | 0 |

The code assigns this grade point to one final-score value for each student and creates `demo_spi_one_course`. This is an illustrative example, not a real semester SPI and not an official Modern College or SPPU grading scale.

## Academic Review Rule

A record receives `Needs academic review` when:

- attendance is below 65%; or
- final examination score is below 50.

It receives `No flag from demo rule` when neither condition is met.

The notebook output is:

- `182` records without a flag: 60.7%
- `118` records requiring demonstration review: 39.3%

These counts are direct results of the fixed synthetic-rule thresholds. The rule is not a validated prediction of failure and must not determine real student actions without faculty approval.

## Result Visualizations

The notebook includes:

- final-score distribution histogram;
- correlation heatmap;
- four feature-versus-final-score plots;
- attendance-versus-final-score plot;
- actual-versus-predicted plot;
- residual distribution and residual-versus-prediction plots;
- attendance and final-score box plots by review status; and
- review-status count bar chart.

Each visualization should be interpreted with the stored synthetic results and project limitations.

## Responsible Use

- Use synthetic data only for educational demonstration unless real data has proper authorization.
- Protect student identity and sensitive information.
- Use approved institutional grading rules where an official result is required.
- Keep faculty or qualified staff responsible for academic decisions.
- Do not use model outputs or review flags for automatic grading, exclusion or discipline.
- Add cross-validation, external validation and bias analysis before real deployment.

## Reproducibility

1. Place the CSV beside the notebook or in the user's Downloads folder.
2. Run code cells sequentially from imports onward.
3. Keep `random_state=42` for the train-test split and Random Forest model.
4. Restart the kernel and rerun setup cells after package or kernel changes.

## References

- pandas documentation: https://pandas.pydata.org/docs/
- scikit-learn documentation: https://scikit-learn.org/stable/
- Matplotlib documentation: https://matplotlib.org/stable/
- Seaborn documentation: https://seaborn.pydata.org/
- Jupyter documentation: https://docs.jupyter.org/
