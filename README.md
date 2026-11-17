# E-Commerce Customer Purchase Prediction Using Logistic Regression

**Company:** ShopSmart  
**Domain:** E-Commerce  
**Learning type:** Supervised Learning  
**ML category:** Binary Classification  
**Algorithm:** Logistic Regression

## 1. Project introduction

ShopSmart is an e-commerce platform where customers browse products, add items to their carts and decide whether to complete an order. The company has customer and website-session information, but it needs a simple way to estimate which sessions are more likely to end in a purchase.

This project uses the supplied 10,000-record dataset to study customer activity and build a Logistic Regression model. The prediction target is `Purchase`: **0 means No Purchase** and **1 means Purchase**. The work follows the objectives in the Sapphire IQ project brief: understand the dataset, preprocess it, train Logistic Regression, evaluate it and make predictions for new customers.

## 2. Problem statement

ShopSmart does not have an automated method to identify likely buyers from customer demographics, browsing activity, cart details and previous order information. The dataset also contains missing values, outliers and categorical columns. These issues must be handled before training a classification model. The aim is to predict whether a customer will purchase during a website session and provide information that can support customer targeting and marketing decisions.

## 3. Objectives

1. Understand the e-commerce dataset and perform exploratory data analysis.
2. Handle missing values and outliers, encode categorical data and scale features.
3. Develop a Logistic Regression model to predict customer purchase behaviour.
4. Evaluate the model and predict purchase decisions for new customer records.

## 4. Dataset description

The original CSV file is retained without modification: `Ecommerce_Purchase_Prediction_DataSet.csv`.

- **Records:** 10,000
- **Columns:** 19
- **Target:** `Purchase`
- **Identifier:** `Customer_ID` (kept in the CSV but excluded from model inputs)
- **Numerical information:** age, session duration, pages and products viewed, cart items and value, discount, previous orders, days since last visit, email open rate, customer rating and returns.
- **Categorical information:** gender, device type, traffic source, membership type and payment method.

The target contains 6,480 purchase records (64.8%) and 3,520 no-purchase records (35.2%). Eleven columns contain missing values. The largest missing counts are `Cart_Value_INR` (325) and `Customer_Rating` (325). Missing values are handled inside the training pipeline rather than by calculating replacement values from the complete dataset.

## 5. Technologies used

- Python
- Jupyter Notebook
- Pandas and NumPy for data handling
- Matplotlib and Seaborn for charts
- Scikit-learn for preprocessing, Logistic Regression and evaluation
- Joblib for saving and loading model artifacts

## 6. Methodology

1. Load the supplied CSV and inspect its structure.
2. Perform exploratory analysis and create the charts in `plots/`.
3. Remove `Customer_ID` from the model features because it is an identifier, not a customer behaviour measurement.
4. Separate the input features from the `Purchase` target.
5. Split the records into 80% training and 20% testing sets using `random_state=42` and stratification.
6. Fit the preprocessing steps using training data only:
   - Numerical missing values: median imputation.
   - Numerical outliers: IQR-based capping, with limits learned from the training partition.
   - Categorical missing values: most-frequent-value imputation.
   - Categorical encoding: one-hot encoding, with unseen categories safely ignored during prediction.
   - Feature scaling: `StandardScaler`, fitted only on training data. It is applied to numerical and encoded categorical features.
7. Train Logistic Regression on the transformed training data.
8. Evaluate once on the held-out test data and save the fitted model and preprocessing pipeline.

The preprocessing steps are combined in a Scikit-learn pipeline. This keeps the training and prediction transformations together and prevents test-set statistics from being used to fit preprocessing. It also means a new customer can be supplied with readable category values such as `Mobile`, `Email` or `Premium` rather than manually encoded numbers.

## 7. Why Logistic Regression was selected

The Sapphire IQ brief specifies Logistic Regression, so the project keeps that algorithm. It is suitable for this binary target because it estimates the probability of the two purchase outcomes. It is also a useful model for a college project because its results can be evaluated with standard classification measures and its coefficients can be inspected to understand how input features are associated with the predicted class. The model is a practical baseline; it is not assumed to capture every complex customer behaviour pattern.

## 8. Exploratory data analysis and observations

The `plots/` folder contains the following charts:

| File | What it shows |
|---|---|
| `01_target_distribution.png` | Counts and share of purchase/no-purchase records |
| `02_numerical_distributions.png` | Distributions of numerical customer and session features |
| `03_categorical_distributions.png` | Counts for the categorical features |
| `04_purchase_rate_by_category.png` | Purchase rate within each category, compared with the overall rate |
| `05_correlation_heatmap.png` | Pairwise correlations among numerical features and the target |
| `06_boxplots_vs_purchase.png` | Numerical feature distributions grouped by purchase outcome |
| `07_missing_values.png` | Missing-value percentage by column |
| `08_feature_coefficients.png` | Largest absolute Logistic Regression coefficients after encoding |
| `09_confusion_matrix.png` | Correct and incorrect test-set classifications |
| `10_roc_auc_curve.png` | True-positive and false-positive trade-off |
| `11_train_vs_test.png` | Training and test metrics side by side |
| `12_metrics_dashboard.png` | Test-set metric summary |

Observations from the supplied dataset:

- Purchases make up 64.8% of the records, so the target is not evenly balanced. Accuracy should therefore be read together with precision, recall, F1-score and the confusion matrix.
- The observed purchase rate is highest for Premium membership (72.13%) and lowest for New membership (60.99%). This is an association in this dataset, not proof that membership status causes a purchase.
- Sessions attributed to Email have a 70.06% purchase rate, higher than the overall 64.8% rate. This may be worth exploring when planning email campaigns, but campaign impact would need a separate test.
- Purchasers have a higher average session duration (13.86 minutes) than non-purchasers (11.74 minutes), and a higher average cart item count (1.73 compared with 1.14).
- Average cart value is ₹2,065.42 for purchasers and ₹1,630.08 for non-purchasers. Cart activity and value are useful behavioural signals to examine.
- The average days since last visit is lower for purchasers (12.46) than non-purchasers (14.88), which is consistent with more recent visitors being somewhat more engaged in this dataset.
- Gender purchase rates are close to one another (Female 64.84%, Male 64.89%, Other 63.16%). The observed differences are small and should not be overstated.

These are descriptive findings from this dataset. They do not establish cause and effect or guarantee the same patterns for ShopSmart's future customers.

## 9. Model training and evaluation

The data is split into 8,000 training records and 2,000 testing records. The following results were generated by running the updated script with the fixed random seed and the training-only preprocessing pipeline.

| Test metric | Result |
|---|---:|
| Accuracy | 70.35% |
| Precision | 72.60% |
| Recall | 87.11% |
| F1-score | 79.20% |
| ROC-AUC | 0.7400 |

The confusion matrix is:

| Actual / Predicted | No Purchase | Purchase |
|---|---:|---:|
| No Purchase | 278 | 426 |
| Purchase | 167 | 1,129 |

The model identifies 1,129 of the 1,296 actual purchases in the test set. It also labels 426 no-purchase sessions as purchases. This means the model has useful purchase recall, but ShopSmart should consider the cost of contacting customers who do not end up purchasing. The ROC-AUC of 0.7400 indicates better ranking performance than a random baseline on this test split; it is not a guarantee of real-world performance.

The script saves the exact metrics to `evaluation_results.json` and regenerates the evaluation charts on every run.

## 10. Business insights for ShopSmart

- The higher purchase rates observed among Premium members and Email traffic sessions suggest that these groups may be useful to study when planning customer communication.
- Higher average cart activity and cart value among purchasers support examining cart activity as part of purchase-intent analysis.
- The model can help create a shortlist of sessions for further marketing review. A campaign should still be tested before assuming it improves conversion.
- The false-positive count matters: sending an offer to a customer who does not purchase has a cost. ShopSmart should choose a prediction threshold based on campaign cost and expected value rather than relying on accuracy alone.
- Results can support data-informed decisions, but should be monitored on newer customer data before any live deployment.

## 11. Predicting new customers

The four sample customer records are defined once in `ecommerce_purchase_prediction.py` and are used by both the notebook and script. The predictions are saved to `sample_customer_predictions.csv`.

For another set of customer details, use `predict_new_customers.py`. Provide the original input columns with category labels (for example, `Gender="Female"` and `Device_Type="Mobile"`). The saved pipeline handles missing values, outlier capping, encoding and scaling before prediction. All required feature names are stored with the model.

## 12. How to run the project

Open a terminal in the project folder and install the dependencies:

```bash
pip install -r requirements.txt
```

Run the full analysis, model training, evaluation, graph generation and sample predictions:

```bash
python ecommerce_purchase_prediction.py
```

Run the separate saved-model prediction example:

```bash
python predict_new_customers.py
```

Open the notebook:

```bash
jupyter notebook Ecommerce_Purchase_Prediction.ipynb
```

Run all notebook cells in order. The notebook calls the same Python script, so the preprocessing, model, sample customer records, graph filenames and evaluation results stay consistent.

## 13. Saved model files

- `model/purchase_prediction_pipeline.joblib` — complete fitted preprocessing and Logistic Regression pipeline; use this for new customer predictions.
- `model/preprocessing_pipeline.joblib` — fitted imputers, outlier limits, encoder and scalers.
- `model/logistic_regression_model.joblib` — fitted Logistic Regression estimator.
- `model/feature_names.joblib` — original input feature order.
- `model/transformed_feature_names.joblib` — feature names after encoding.
- `model/model_metadata.json` — target labels, feature groups, settings and evaluation metrics.

## 14. Limitations and future improvements

- The evaluation uses one stratified train-test split. Cross-validation and testing on a later time period would give a stronger estimate of how the model may perform on future sessions.
- The model is limited to the columns and patterns present in the supplied dataset. Customer behaviour can change over time.
- Logistic Regression provides a relatively simple decision boundary and may not capture every non-linear relationship.
- The model's recall is higher than its precision, and the confusion matrix shows a noticeable number of false positives. The decision threshold should be reviewed against actual marketing costs.
- Category relationships and feature coefficients show associations, not causal effects. A controlled campaign experiment is needed to measure whether a marketing action improves sales.
- Before live use, ShopSmart should monitor model performance, check for changes in customer data and review privacy and responsible-use requirements.

Possible future work includes cross-validation, threshold tuning based on business costs, testing on newer sessions, and comparing the required Logistic Regression model with other algorithms as a separate extension. The core project model remains Logistic Regression as specified in the Sapphire IQ brief.

## 15. Conclusion

This project uses the original ShopSmart customer dataset to study purchase behaviour and train a Logistic Regression classifier. It completes the four Sapphire IQ objectives: exploratory analysis, preprocessing, model development, and evaluation with new-customer predictions. The updated workflow splits the data before fitting imputers, outlier limits, categorical encoders and scalers, which prevents the test data from influencing those steps. The saved pipeline also makes it possible to predict from raw customer details with readable categorical values.

The test results show that the model identifies many of the purchasing sessions, while also producing false positives. The findings can help ShopSmart decide what customer behaviours and marketing segments to investigate further. The model is a starting point for analysis and should be validated on newer data before business deployment.
