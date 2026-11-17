"""Load the saved ShopSmart pipeline and predict from raw customer values."""
from pathlib import Path
import joblib
import pandas as pd

BASE_DIR = Path(__file__).resolve().parent
PIPELINE_PATH = BASE_DIR / "model" / "purchase_prediction_pipeline.joblib"


def predict_customers(customers: pd.DataFrame) -> pd.DataFrame:
    """Return class predictions and purchase probabilities for raw input rows."""
    pipeline = joblib.load(PIPELINE_PATH)
    expected = pipeline.named_steps["preprocessor"].feature_names_in_.tolist()
    missing = [column for column in expected if column not in customers.columns]
    extra = [column for column in customers.columns if column not in expected]
    if missing:
        raise ValueError(f"Missing required customer columns: {missing}")
    if extra:
        customers = customers.drop(columns=extra)
    customers = customers[expected]
    result = customers.copy()
    result["Predicted_Purchase"] = pipeline.predict(customers)
    result["Purchase_Probability"] = pipeline.predict_proba(customers)[:, 1]
    result["Prediction_Label"] = result["Predicted_Purchase"].map({0: "No Purchase", 1: "Purchase"})
    return result


if __name__ == "__main__":
    sample = pd.DataFrame({
        "Age": [28, 42], "Gender": ["Female", "Male"],
        "Device_Type": ["Mobile", "Desktop"],
        "Traffic_Source": ["Email", "Organic"],
        "Membership_Type": ["Premium", "New"],
        "Payment_Method": ["UPI", "Credit Card"],
        "Session_Duration_Min": [18.0, 5.0], "Pages_Viewed": [9, 3],
        "Products_Viewed": [6, 1], "Cart_Items": [3, 0],
        "Cart_Value_INR": [2200.0, 100.0], "Discount_Percent": [10.0, 2.0],
        "Previous_Orders": [4, 0], "Days_Since_Last_Visit": [3.0, 75.0],
        "Email_Open_Rate": [0.7, 0.1], "Customer_Rating": [4.3, 2.5],
        "Returns_Last_Year": [1, 0],
    })
    print(predict_customers(sample).to_string(index=False))
