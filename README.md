# E-Commerce Customer Purchase Prediction Using Logistic Regression

**Author:** Aadityya Manoj Naik  
**Company:** ShopSmart  
**Domain:** E-Commerce Analytics  
**Learning Type:** Supervised Learning  
**ML Category:** Binary Classification  
**Algorithm:** Logistic Regression  
**Tools:** Python, Pandas, NumPy, Matplotlib, Seaborn, Scikit-learn, Jupyter Notebook

## 1. Project Overview

In this project, I developed a machine learning model to predict whether an e-commerce customer will complete a purchase during a website session.

The project uses customer demographics, browsing activity, cart information and previous order details to study purchasing behaviour. I used Logistic Regression to classify customer sessions into two categories: Purchase (1) and No Purchase (0).

The project follows the objectives provided in the Sapphire IQ project brief, including data exploration, preprocessing, model training, evaluation and predictions for new customers.

## 2. Problem Statement

ShopSmart needs a simple way to identify customer sessions that are more likely to result in a purchase.

The supplied dataset contains missing values, outliers and categorical features that need to be handled before training a machine learning model.

The objective is to prepare the data, build a Logistic Regression classifier and evaluate how well it predicts customer purchase decisions.

## 3. Project Objectives

- Understand the e-commerce dataset through exploratory data analysis.
- Handle missing values and unusual numerical values.
- Encode categorical features and scale input variables.
- Develop a Logistic Regression classification model.
- Evaluate model performance using classification metrics.
- Predict purchase decisions for new customer records.

## 4. Dataset Description

**Dataset file:** `Ecommerce_Purchase_Prediction_DataSet.csv`

| Detail | Information |
|---|---|
| Total records | 10,000 |
| Total columns | 19 |
| Target column | Purchase |
| Identifier | Customer_ID |
| Purchase records | 6,480 (64.8%) |
| No-purchase records | 3,520 (35.2%) |

The dataset contains the following types of information:

- **Numerical features:** Age, session duration, pages viewed, products viewed, cart items, cart value, discount, previous orders, days since last visit, email open rate, customer rating and returns.
- **Categorical features:** Gender, device type, traffic source, membership type and payment method.

The `Customer_ID` column is retained in the original dataset but excluded from model inputs because it is an identifier rather than a behavioural measurement.

## 5. Data Preparation and Preprocessing

I used a Scikit-learn preprocessing pipeline to prepare the dataset before model training.

The main steps were:

1. Loaded and inspected the original CSV dataset.
2. Performed exploratory data analysis and checked missing values.
3. Split the dataset into 80% training data and 20% testing data using stratification and `random_state=42`.
4. Filled missing numerical values using median imputation.
5. Handled numerical outliers using IQR-based capping.
6. Filled missing categorical values using the most frequent value.
7. Converted categorical values into numerical features using One-Hot Encoding.
8. Applied StandardScaler to the transformed features.
9. Trained the model using the processed training data.

All preprocessing steps were fitted using training data only. This helps prevent information from the test dataset from influencing the training process.

## 6. Technologies Used

- Python
- Jupyter Notebook
- Pandas and NumPy
- Matplotlib and Seaborn
- Scikit-learn
- Joblib

## 7. Exploratory Data Analysis

The project includes visualizations to understand customer behaviour and dataset characteristics.

| Chart | Purpose |
|---|---|
| Target Distribution | Purchase and no-purchase distribution |
| Numerical Distributions | Distribution of numerical features |
| Categorical Distributions | Distribution of categorical features |
| Purchase Rate by Category | Purchase rates across customer categories |
| Correlation Heatmap | Relationships among numerical variables |
| Boxplots vs Purchase | Numerical feature comparisons by purchase outcome |
| Missing Values | Missing-value percentage by column |
| Feature Coefficients | Important Logistic Regression coefficients |
| Confusion Matrix | Correct and incorrect predictions |
| ROC-AUC Curve | Classification performance |
| Train vs Test | Comparison of training and testing metrics |
| Metrics Dashboard | Summary of model evaluation results |

## 8. Key Findings

The following observations were obtained from the supplied dataset:

- Purchases account for 64.8% of all records, while no-purchase sessions account for 35.2%.
- Premium membership has the highest observed purchase rate at 72.13%.
- New membership has the lowest observed purchase rate at 60.99%.
- Email traffic sessions have a purchase rate of 70.06%, above the overall rate of 64.8%.
- Purchasers have an average session duration of 13.86 minutes, compared with 11.74 minutes for non-purchasers.
- Purchasers have an average cart item count of 1.73, compared with 1.14 for non-purchasers.
- Average cart value is ₹2,065.42 for purchasers and ₹1,630.08 for non-purchasers.
- Average days since the last visit is 12.46 for purchasers and 14.88 for non-purchasers.
- Purchase rates across gender categories are close: Female 64.84%, Male 64.89% and Other 63.16%.

These findings describe patterns in the supplied dataset. They do not prove that any particular customer characteristic causes a purchase.

## 9. Model Development and Evaluation

Logistic Regression was selected because the target variable contains two possible outcomes: Purchase and No Purchase.

The dataset was divided into:

- Training data: 8,000 records (80%)
- Testing data: 2,000 records (20%)

The model was evaluated using the following metrics:

| Evaluation Metric | Result |
|---|---:|
| Accuracy | 70.35% |
| Precision | 72.60% |
| Recall | 87.11% |
| F1-Score | 79.20% |
| ROC-AUC | 0.7400 |

### Confusion Matrix

| Actual / Predicted | No Purchase | Purchase |
|---|---:|---:|
| No Purchase | 278 | 426 |
| Purchase | 167 | 1,129 |

The model correctly identified 1,129 actual purchase sessions out of 1,296 in the test dataset.

It also classified 426 no-purchase sessions as purchases. This shows that the model identifies a large proportion of purchasing sessions, but it also produces false positives.

The results should be considered together rather than judging the model using accuracy alone.

## 10. Business Insights and Recommendations

Based on the analysis, the following points may be useful for ShopSmart:

- Study Premium membership customers to understand their purchasing behaviour.
- Explore email traffic campaigns because these sessions show a higher observed purchase rate in the dataset.
- Examine cart activity and cart value as potential indicators of purchase intent.
- Use model predictions to shortlist customer sessions for further marketing review.
- Consider the cost of false-positive predictions when selecting a classification threshold.
- Monitor performance on newer customer data before considering real-world deployment.

These are recommendations for further investigation, not guaranteed ways to increase sales.

## 11. Predicting New Customers

The project includes a separate script for predicting purchase decisions for new customer records.

- `predict_new_customers.py` accepts customer details using the original input column names.
- Category values can be supplied in readable form, such as `Mobile`, `Email` and `Premium`.
- The saved preprocessing pipeline handles missing values, outlier capping, encoding and scaling.
- Predictions are saved to `sample_customer_predictions.csv`.

Four sample customer records are also defined in the main Python script and reused by the notebook.

## 12. Saved Model Files

The project saves the following model artifacts:

| File | Purpose |
|---|---|
| `purchase_prediction_pipeline.joblib` | Complete fitted preprocessing and prediction pipeline |
| `preprocessing_pipeline.joblib` | Fitted preprocessing steps |
| `logistic_regression_model.joblib` | Trained Logistic Regression model |
| `feature_names.joblib` | Original input feature order |
| `transformed_feature_names.joblib` | Feature names after encoding |
| `model_metadata.json` | Model configuration and evaluation information |

## 13. How to Run the Project

### Step 1: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 2: Run the main analysis

```bash
python ecommerce_purchase_prediction.py
```

This runs the analysis, model training, evaluation, chart generation and sample predictions.

### Step 3: Predict new customers

```bash
python predict_new_customers.py
```

### Step 4: Open the Jupyter Notebook

```bash
jupyter notebook Ecommerce_Purchase_Prediction.ipynb
```

Run the notebook cells in order.

## 14. Limitations and Future Improvements

- The evaluation uses one stratified train-test split. Cross-validation could provide a stronger evaluation.
- The model depends on the features and patterns available in the supplied dataset.
- Logistic Regression may not capture every complex or non-linear customer behaviour pattern.
- The model produces false-positive predictions, so the classification threshold should be reviewed according to business requirements.
- The observed relationships do not establish cause and effect.
- Model performance should be monitored using newer customer data before deployment.

Future improvements could include threshold tuning, cross-validation, testing on newer sessions and comparing Logistic Regression with other classification algorithms as an extension.

## 15. Conclusion

This project helped me apply machine learning techniques to an e-commerce purchase prediction problem.

I explored the supplied customer dataset, performed preprocessing, trained a Logistic Regression classifier and evaluated its performance using multiple classification metrics.

The final model achieved 70.35% accuracy and 0.7400 ROC-AUC on the test dataset. The saved pipeline also makes it possible to predict purchase outcomes for new customer records using the original input features.

Overall, this project provided practical experience in exploratory data analysis, machine learning pipelines, model evaluation and customer purchase prediction.