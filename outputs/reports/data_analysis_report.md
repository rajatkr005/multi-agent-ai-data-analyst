# Comprehensive Dataset Analysis Report

## 1. Executive Summary
This report provides a comprehensive analysis of the Titanic dataset (comprising 891 records and 12 variables). The analysis covers data quality, statistical insights, key visualizations, anomaly detection findings, and actionable recommendations. Overall, the dataset reveals stark survival disparities heavily influenced by gender and socioeconomic class (`Pclass`). Data quality checks identified missing values in `Age`, `Cabin`, and `Embarked`, while outlier detection flagged extreme values in `Fare` and `Age`.

---

## 2. Dataset Overview
- **Total Records (Rows):** 891
- **Total Columns:** 12 (`PassengerId`, `Survived`, `Pclass`, `Name`, `Sex`, `Age`, `SibSp`, `Parch`, `Ticket`, `Fare`, `Cabin`, `Embarked`)
- **Numeric Columns:** `PassengerId`, `Survived`, `Pclass`, `Age`, `SibSp`, `Parch`, `Fare`
- **Categorical Columns:** `Name`, `Sex`, `Ticket`, `Cabin`, `Embarked`
- **Duplicate Rows:** 0

---

## 3. Data Quality Assessment
Evaluation of missing values and data integrity across the 891 records revealed:
- **Missing Values:**
  - `Age`: 177 missing values (19.87%)
  - `Cabin`: 687 missing values (77.10%)
  - `Embarked`: 2 missing values (0.22%)
- **Constant Columns:** None detected.

---

## 4. Data Cleaning Summary
*Note: No data has been modified or cleaned in the source dataset; the following recommendations were formulated during the cleaning review process:*
- **Age:** Recommended imputation using median or regression models based on `Pclass` and `Sex` rather than dropping or assuming zero.
- **Cabin:** Retained as a binary indicator for cabin presence due to high sparsity (77.1% missing).
- **Embarked:** Imputation with the mode (most frequent port) recommended for the 2 missing records.

---

## 5. Statistical Analysis
### Overall Metrics
- **Survival Rate:** 38.38% overall mean.
- **Age:** Mean age of **29.70 years** (Standard Deviation: **14.53 years**).
- **Fare:** Mean fare of **32.20**, with a maximum of **512.33** (indicating right-skewness).

### Categorical Distributions
- **Sex:** Male: 577 (64.76%), Female: 314 (35.24%).
- **Pclass:** Class 1: 216 (24.24%), Class 2: 184 (20.65%), Class 3: 491 (55.11%).
- **Embarked:** S: 644 (72.28%), C: 168 (18.86%), Q: 77 (8.64%), Missing: 2 (0.22%).

### Key Group Comparisons
- **Survival by Gender (`Sex`):**
  - Female Survival Rate: **74.20%**
  - Male Survival Rate: **18.89%**
- **Survival by Passenger Class (`Pclass`):**
  - Class 1 Survival Rate: **62.96%**
  - Class 2 Survival Rate: **47.28%**
  - Class 3 Survival Rate: **24.24%**

---

## 6. Visualization Summary
Four interactive charts were successfully generated:
1. **Survival Rate by Passenger Class and Sex** (`outputs\charts\Survival_Rate_by_Passenger_Class_and_Sex.html`): Grouped bar chart illustrating survival probabilities across classes and gender groups.
2. **Passenger Count by Embarkation Port and Survival** (`outputs\charts\Passenger_Count_by_Embarkation_Port_and_Survival.html`): Stacked/grouped bar chart showing passenger counts and survival outcomes by port.
3. **Distribution of Passenger Class** (`outputs\charts\Distribution_of_Passenger_Class.html`): Bar chart displaying total passenger counts per ticket class using count aggregation.
4. **Survival Rate by Passenger Class** (`outputs\charts\Survival_Rate_by_Passenger_Class.html`): Bar chart using mean aggregation to highlight overall survival probability by passenger class.

---

## 7. Anomaly Detection Findings
- **Univariate Outliers (IQR Method):**
  - `Age`: 11 statistical outliers (1.54%), spanning ages 65 to 80.
  - `Fare`: 116 statistical outliers (13.02%), with values extending up to 512.33.
- **Multivariate Anomalies (Isolation Forest):**
  - Configured with 5% contamination on numeric features (`Age`, `Fare`).
  - Flagged **36 anomalies** (5.04% of total rows analyzed), capturing unusual combinations of age and fare (e.g., age 35 with fare 512.33, or age 19 with fare 263).
- **Distinction:** Flagged statistical outliers represent valid extreme distributions and rare multivariate combinations rather than confirmed data errors.

---

## 8. Key Insights
1. **Gender Disparity:** Female passengers had a vastly higher survival rate (74.20%) compared to male passengers (18.89%), reflecting maritime evacuation protocols ("women and children first").
2. **Socioeconomic Impact:** Passenger class (`Pclass`) strongly correlated with survival, where first-class passengers experienced a 62.96% survival rate compared to 24.24% for third-class passengers.
3. **Fare Skewness:** Ticket fares exhibited significant right-skewness and extreme upper-bound outliers (up to 512.33), corresponding to luxury accommodations.

---

## 9. Limitations
1. **Missing Data:** Significant missingness in `Age` (19.87%) and `Cabin` (77.10%) limits complete-case analysis.
2. **Methodological Constraints:** IQR and Isolation Forest flag mathematical extremes based on distribution thresholds and do not independently determine business validity or causality.
3. **Domain Agnosticism:** Automated anomaly detection methods operate without incorporating external historical verification.

---

## 10. Recommendations
1. **Handle Missing Values Robustly:** Impute missing `Age` values using conditional models (e.g., based on `Pclass` and `Sex`) rather than simple mean substitution or row deletion. Treat `Cabin` as a binary presence indicator.
2. **Model Feature Engineering:** Leverage the strong predictive power of `Sex` and `Pclass` in predictive modeling, and consider transforming `Fare` (e.g., via log-scaling) to mitigate skewness.
3. **Domain-Specific Validation:** Treat identified outliers in `Fare` and `Age` as valid high-value or demographic extremes rather than discarding them as errors.

---

## 11. Conclusion
The Titanic dataset exhibits clear sociological patterns where survival was heavily dictated by gender and passenger class. While data quality challenges exist (notably in missing age and cabin records), the underlying signal is strong and well-supported by statistical analysis, interactive visualizations, and outlier evaluations.