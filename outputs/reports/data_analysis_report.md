# Comprehensive Data Analysis Report: Titanic Dataset

## 1. Executive Summary
This report provides a comprehensive analysis of the Titanic passenger dataset ($891$ rows, $12$ columns). The analysis covers data profile characteristics, data quality assessments, proposed cleaning operations, statistical distributions, generated visualizations, anomaly detection findings, key insights, methodological limitations, and actionable recommendations. 

Key takeaways include:
- **Overall Survival Rate:** $38.38\%$
- **Gender Disparity:** Females experienced a significantly higher survival rate ($74.20\%$) compared to males ($18.89\%$).
- **Socioeconomic Disparity:** Survival rates strongly correlated with passenger class (`Pclass`), ranging from $62.96\%$ in First Class to $24.24\%$ in Third Class.
- **Data Quality:** Significant missingness was observed in `Cabin` ($77.10\%$) and `Age` ($19.87\%$).

---

## 2. Dataset Overview
- **Total Records (Rows):** $891$
- **Total Columns:** $12$
- **Column Names & Data Types:**
  - `PassengerId` (int64)
  - `Survived` (int64)
  - `Pclass` (int64)
  - `Name` (str)
  - `Sex` (str)
  - `Age` (float64)
  - `SibSp` (int64)
  - `Parch` (int64)
  - `Ticket` (str)
  - `Fare` (float64)
  - `Cabin` (str)
  - `Embarked` (str)
- **Duplicate Rows:** $0$

---

## 3. Data Quality Assessment
- **Missing Values:**
  - `Age`: $177$ missing values ($19.87\%$)
  - `Cabin`: $687$ missing values ($77.10\%$)
  - `Embarked`: $2$ missing values ($0.22\%$)
- **Constant Columns:** None
- **Structural Observations:** The dataset exhibits high missingness in cabin records and age values, which requires careful handling prior to modeling.

---

## 4. Data Cleaning Summary
*Note: Data cleaning was planned and proposed, but no data was changed; human approval is required before applying these operations.*

- **Proposed Operations:**
  1. **`Age`:** Median imputation ($28.0$). Risk: May introduce statistical bias.
  2. **`Cabin`:** Mode imputation ("B96 B98"). Risk: May introduce statistical bias.
  3. **`Embarked`:** Mode imputation ("S"). Risk: May introduce statistical bias.
- **Original Dataset Status:** Unmodified.

---

## 5. Statistical Analysis
- **Central Tendency & Metrics:**
  - Survival Mean: $0.3838$ ($38.38\%$)
  - Age Mean: $29.70$ years (min: $0.42$, max: $80.0$)
  - Fare Mean: $32.20$ (max: $512.33$)
- **Demographic Counts & Percentages:**
  - **Sex:** Male $577$ ($64.76\%$), Female $314$ ($35.24\%$)
  - **Passenger Class (`Pclass`):** Class 3: $491$ ($55.11\%$), Class 1: $216$ ($24.24\%$), Class 2: $184$ ($20.65\%$)
- **Group Analyses (Survival):**
  - **By Sex:** Female survival rate = $74.20\%$; Male survival rate = $18.89\%$
  - **By Pclass:** Class 1 survival rate = $62.96\%$; Class 2 survival rate = $47.28\%$; Class 3 survival rate = $24.24\%$
- **Correlations with Survival:**
  - Fare vs. Survived: Weak-to-moderate positive correlation ($0.2573$)
  - Age vs. Survived: Very weak negative correlation ($-0.0772$)

---

## 6. Visualization Summary
Four key visualizations were successfully generated and confirmed:
1. **Survival Rate by Passenger Class and Sex** (`outputs/charts/Survival_Rate_by_Passenger_Class_and_Sex.html`): Grouped bar chart comparing mean survival rates across passenger classes and gender.
2. **Passenger Count by Embarked Port** (`outputs/charts/Passenger_Count_by_Embarked_Port.html`): Bar chart showing passenger counts per embarkation port using count aggregation.
3. **Distribution of Passenger Age** (`outputs/charts/Distribution_of_Passenger_Age.html`): Histogram illustrating the spread of passenger ages ($714$ valid values).
4. **Distribution of Passenger Fare** (`outputs/charts/Distribution_of_Passenger_Fare.html`): Histogram showing ticket pricing distribution, highlighting right-skewness and high-end outliers ($891$ values).

---

## 7. Anomaly Detection Findings
- **Univariate Outliers (IQR Method):**
  - **`Age`:** $11$ outliers detected ($1.54\%$). Valid values range up to $80.0$ years (statistical upper bound: $64.8125$).
  - **`Fare`:** $116$ outliers detected ($13.02\%$). Reflects highly right-skewed pricing with values reaching up to $512.3292$ (statistical upper bound: $65.6344$).
- **Multivariate Anomalies (Isolation Forest):**
  - Evaluated on continuous numeric features (`Age`, `Fare`) with a contamination level of $0.05$.
  - **Anomaly Count:** $36$ anomalies detected ($5.04\%$).
  - **Interpretation:** These represent statistically unusual combinations of age and fare (e.g., age $35$ with a fare of $512.3292$, or age $19$ with a fare of $263.0$). These are **statistical outliers**, not confirmed data entry errors.

---

## 8. Key Insights
1. **Gender and Socioeconomic Priority:** Being female and traveling in First Class were the two strongest demographic predictors of survival on the Titanic.
2. **Fare Skewness:** Ticket pricing varied drastically, with a small percentage of passengers paying extremely high fares (up to $512.33$), reflecting luxury accommodations.
3. **Age Range:** Passengers spanned a wide age demographic from infants under half a year old ($0.42$) up to seniors aged $80$.

---

## 9. Limitations
- **Missing Data:** Almost $20\%$ of age values and over $77\%$ of cabin values are missing, which can impact models or analyses relying on complete case analysis.
- **Skewed Distributions:** Metrics like `Fare` are heavily right-skewed, meaning standard parametric bounds (such as IQR lower bounds producing negative values) must be interpreted with caution.
- **Observational Nature:** Relationships (such as higher fare correlating with survival) reflect observational associations rather than direct causal proof.

---

## 10. Recommendations
1. **Handle Missing Data with Care:** If imputing missing values for modeling, compare median/mode imputation against advanced methods (e.g., KNN or predictive imputation) to minimize statistical bias.
2. **Transform Skewed Features:** Apply log transformations or scaling to `Fare` prior to regression or distance-based machine learning algorithms.
3. **Retain Outliers:** Do not drop statistical outliers in `Fare` or `Age`, as they represent valid historical extremes.

---

## 11. Conclusion
The Titanic dataset reveals stark demographic disparities in survival outcomes, heavily favoring women and higher-class passengers. While data quality challenges exist (notably missing `Cabin` and `Age` values, and skewed `Fare` distributions), the dataset provides robust insights into historical maritime disaster demographics.
