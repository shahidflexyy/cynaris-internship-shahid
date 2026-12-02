# W1D4 Exploratory Data Analysis (EDA) Narrative

## Five Key Observations (`df.info()`, `df.describe()`, `df.isnull().sum()`)
1. The dataset contains 30 rows and 6 columns (4 numeric, 1 categorical `city`, 1 ID).
2. Two numeric columns contain missing values: `cgpa` (1 null) and `coding_score` (1 null).
3. `ctc_lpa` has a median near ~15 LPA but a max of 48.0 LPA, showing strong right-skewness.
4. `cgpa` spans 0.00 to ~9.5, where 0.00 drags down the mean relative to the median.
5. `coding_score` and `internships` correlate positively with `ctc_lpa` in the correlation heatmap.

## EDA Narrative (~200 Words)
Exploratory analysis of the 30-candidate Indian placement dataset reveals clear, actionable relationships alongside distinct data quality issues. Most candidates cluster in major tech hubs—led by Bengaluru, Hyderabad, and Pune—and typically hold a CGPA between 7.2 and 8.8, coding scores around 70–85, and one prior internship. The correlation heatmap confirms that coding assessment performance and prior internship count correlate most strongly with offered compensation (`ctc_lpa`), whereas raw candidate ID shows no meaningful relationship.

However, distribution plots and summary statistics surface two suspicious anomalies. First, row 12 records a `cgpa` of `0.00`, which is impossible for a graduating candidate and likely represents an unencoded missing value or form-entry default. Second, row 27 shows an extreme `ctc_lpa` spike of `48.0 LPA`—more than three times the median package—creating heavy right-skewness in the target distribution. Additionally, `cgpa` and `coding_score` each contain one missing (`NaN`) entry.

Before training any regression or classification model, three fixes are required: convert `cgpa == 0.0` to `NaN`, impute missing `cgpa` and `coding_score` values using training-fold medians, and apply `RobustScaler` or log-transformation to prevent the 48.0 LPA outlier from distorting model weights.
