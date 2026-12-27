# Bank Customer Churn Prediction (Artificial Neural Network)

A deep learning binary classification model built with **TensorFlow / Keras** to predict customer attrition (`Exited`) using historical banking data (`Churn_Modeling.csv`). 

Because customer churn datasets are naturally imbalanced (~80% retained vs. ~20% churned), this project demonstrates how applying **balanced class weights** during training significantly improves recall on at-risk customers.

---

## 🧠 Model Architecture & Training
* **Input Layer:** 12 features (One-Hot Encoded `Geography`, Label Encoded `Gender`, and 8 numerical banking features)
* **Hidden Layer:** 1 Dense layer (`6` units, `ReLU` activation)
* **Output Layer:** 1 Dense layer (`1` unit, `Sigmoid` activation)
* **Optimization:** `Adam` optimizer, `binary_crossentropy` loss, `batch_size=10`, `epochs=20` with `class_weight="balanced"`

---

## 📊 Model Performance & Iteration

Evaluated on a held-out test set of **2,000 customers** (`test_size=0.2`, `random_state=0`, 1,595 retained vs. 405 churned):

| Metric | Baseline ANN | Class-Weighted ANN | Impact |
| :--- | :---: | :---: | :--- |
| **Overall Accuracy** | 85.90% | 76.70% | Trade-off for higher sensitivity |
| **Churn Recall (Class `1`)** | 51.60% | **79.51%** | **+27.91%** boost in catching churners |
| **Churn Precision (Class `1`)** | 70.85% | 45.67% | Higher false-positive rate |
| **Churn F1-Score (Class `1`)** | 0.5971 | 0.5802 | Balanced harmonic score |
| **Test Loss** | 0.3380 | 0.4749 | Expected shift under weighted loss |

### Key Takeaway
* **Baseline Model:** Caught **209 / 405** leaving customers (missed 196).
* **Class-Weighted Model:** Caught **322 / 405** leaving customers (cut missed churners by more than half, catching **+113** additional at-risk customers).

---

## 📁 Repository Structure
```text
├── customer_churn_prediction.ipynb   # End-to-end preprocessing, training, and evaluation
├── churn_ann_model.keras             # Trained TensorFlow/Keras ANN model
├── label_encoder.pkl                 # Fitted LabelEncoder for Gender
├── column_transformer.pkl            # Fitted ColumnTransformer (OneHotEncoder for Geography)
├── scaler.pkl                        # Fitted StandardScaler
├── requirements.txt                  # Python dependencies
└── README.md                         # Project documentation
```

---

## 🚀 Quick Inference Example

To load the saved model and preprocessors to score a new customer:

```python
import joblib
import pandas as pd
import tensorflow as tf

# Load trained model and preprocessors
model = tf.keras.models.load_model("churn_ann_model.keras")
le = joblib.load("label_encoder.pkl")
ct = joblib.load("column_transformer.pkl")
sc = joblib.load("scaler.pkl")

# Sample customer profile
cust_df = pd.DataFrame({
    "CreditScore":,
    "Geography": ["France"],
    "Gender": le.transform(["Male"]),
    "Age":,
    "Tenure":,
    "Balance":,
    "NumOfProducts":,
    "HasCrCard":,
    "IsActiveMember":,
    "EstimatedSalary": [50000]
})

# Transform and predict
encoded_cust = ct.transform(cust_df)
scaled_cust = sc.transform(encoded_cust)
proba = model.predict(scaled_cust)[0][0]
prediction = int(proba > 0.5)

print(f"Churn probability: {proba:.4f} --> Exited prediction: {prediction}")
```

---

## 🛠️ Tech Stack
* **Python 3**
* **TensorFlow / Keras**
* **Scikit-Learn** (`LabelEncoder`, `OneHotEncoder`, `ColumnTransformer`, `StandardScaler`, `compute_class_weight`)
* **Pandas & NumPy**
* **Joblib**
* **streamlit**

## 🚀 Live Web App
Try the interactive churn predictor directly in your browser:  
👉 **[Launch Bank Customer Churn Predictor](https://streamlit.app)**
