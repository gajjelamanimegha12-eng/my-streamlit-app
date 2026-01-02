import streamlit as st
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_curve, roc_auc_score
from matplotlib.colors import ListedColormap

# ============================
# PAGE CONFIG
# ============================
st.set_page_config(page_title="Logistic Regression Dashboard", layout="wide")

st.title("🚗 AutoBuy Insight ")
st.subheader("Intelligent Vehicle Purchase Prediction Dashboard ")
st.markdown("---")

# ============================
# SIDEBAR
# ============================
st.sidebar.header("📂 Upload & Settings")

train_file = st.sidebar.file_uploader(
    "Upload TRAINING CSV",
    type=["csv"]
)

if train_file is None:
    st.info("👈 Upload a TRAINING CSV from the sidebar")
    st.stop()

# ============================
# LOAD DATA
# ============================
data = pd.read_csv(train_file)
st.subheader("🔍 Dataset Preview")
st.dataframe(data.head())

# ============================
# COLUMN SELECTION
# ============================
st.sidebar.subheader("⚙️ Column Selection")

feature_cols = st.sidebar.multiselect(
    "Select EXACTLY TWO Feature Columns",
    data.columns
)

target_col = st.sidebar.selectbox(
    "Select Target Column",
    data.columns
)

# ============================
# HYPERPARAMETERS
# ============================
st.sidebar.subheader("🎛️ Hyperparameters")
C_value = st.sidebar.slider("Regularization (C)", 0.01, 10.0, 1.0)
max_iter = st.sidebar.slider("Max Iterations", 100, 2000, 1000)

if len(feature_cols) != 2:
    st.warning("⚠️ Please select EXACTLY TWO feature columns")
    st.stop()

# ============================
# FEATURE ENCODING
# ============================
X_df = data[feature_cols].copy()
feature_encoders = {}

for col in X_df.columns:
    if X_df[col].dtype == "object":
        le = LabelEncoder()
        X_df[col] = le.fit_transform(X_df[col])
        feature_encoders[col] = le

X = X_df.values

# ============================
# TARGET HANDLING (SAFE)
# ============================
y_raw = data[target_col]

if y_raw.dtype == "object":
    target_encoder = LabelEncoder()
    y = target_encoder.fit_transform(y_raw)
    st.info(
        f"Target encoded: "
        f"{dict(zip(target_encoder.classes_, target_encoder.transform(target_encoder.classes_)))}"
    )
else:
    y = y_raw.values

# ============================
# TRAIN TEST SPLIT
# ============================
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=0
)

# ============================
# SCALING
# ============================
sc = StandardScaler()
X_train = sc.fit_transform(X_train)
X_test = sc.transform(X_test)

# ============================
# MODEL
# ============================
model = LogisticRegression(C=C_value, max_iter=max_iter)
model.fit(X_train, y_train)

# ============================
# ACCURACY
# ============================
st.subheader("📈 Model Performance")

c1, c2 = st.columns(2)
c1.metric("Training Accuracy", f"{model.score(X_train, y_train):.2f}")
c2.metric("Testing Accuracy", f"{model.score(X_test, y_test):.2f}")

# ============================
# ROC CURVE (BINARY ONLY)
# ============================
if len(np.unique(y_test)) == 2:
    st.subheader("📉 ROC Curve")

    y_prob = model.predict_proba(X_test)[:, 1]
    auc = roc_auc_score(y_test, y_prob)
    fpr, tpr, _ = roc_curve(y_test, y_prob)

    fig, ax = plt.subplots()
    ax.plot(fpr, tpr, label=f"AUC = {auc:.2f}")
    ax.plot([0, 1], [0, 1], "k--")
    ax.set_xlabel("False Positive Rate")
    ax.set_ylabel("True Positive Rate")
    ax.legend()
    st.pyplot(fig)
else:
    st.info("ℹ️ ROC Curve available only for binary targets")

# ============================
# TRAINING SET DECISION BOUNDARY
# ============================
st.subheader("📊  Model Training Visualization")

X_set, y_set = X_train, y_train
X1, X2 = np.meshgrid(
    np.arange(X_set[:, 0].min() - 1, X_set[:, 0].max() + 1, 0.01),
    np.arange(X_set[:, 1].min() - 1, X_set[:, 1].max() + 1, 0.01)
)

fig, ax = plt.subplots()
ax.contourf(
    X1,
    X2,
    model.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
    alpha=0.75,
    cmap=ListedColormap(("red", "green"))
)

for i, j in enumerate(np.unique(y_set)):
    ax.scatter(
        X_set[y_set == j, 0],
        X_set[y_set == j, 1],
        c=ListedColormap(("red", "green"))(i),
        label=j
    )

ax.set_xlabel(feature_cols[0])
ax.set_ylabel(feature_cols[1])
ax.legend()
st.pyplot(fig)

# ============================
# TESTING SET DECISION BOUNDARY
# ============================
st.subheader("📊 Testing Set Decision Boundary")

X_set, y_set = X_test, y_test
X1, X2 = np.meshgrid(
    np.arange(X_set[:, 0].min() - 1, X_set[:, 0].max() + 1, 0.01),
    np.arange(X_set[:, 1].min() - 1, X_set[:, 1].max() + 1, 0.01)
)

fig, ax = plt.subplots()
ax.contourf(
    X1,
    X2,
    model.predict(np.array([X1.ravel(), X2.ravel()]).T).reshape(X1.shape),
    alpha=0.75,
    cmap=ListedColormap(("red", "green"))
)

for i, j in enumerate(np.unique(y_set)):
    ax.scatter(
        X_set[y_set == j, 0],
        X_set[y_set == j, 1],
        c=ListedColormap(("red", "green"))(i),
        label=j
    )

ax.set_xlabel(feature_cols[0])
ax.set_ylabel(feature_cols[1])
ax.legend()
st.pyplot(fig)

# ============================
# SLIDER PREDICTION
# ============================
st.markdown("---")
st.subheader("🎚️ Predict Using Sliders")

slider_vals = []

for col in feature_cols:
    if col in feature_encoders:
        val = st.slider(col, 0, 1, 0)
    else:
        val = st.slider(
            col,
            float(data[col].min()),
            float(data[col].max()),
            float(data[col].mean())
        )
    slider_vals.append(val)

user_input = sc.transform([slider_vals])
prediction = model.predict(user_input)[0]

st.success(f"Prediction Result: {prediction}")

# ============================
# FUTURE CSV PREDICTION
# ============================
with st.expander("🔮 Upload FUTURE CSV for Prediction"):
    future_file = st.file_uploader(
        "Upload Future CSV (same feature columns)",
        type=["csv"],
        key="future"
    )

    if future_file is not None:
        future_data = pd.read_csv(future_file)
        st.dataframe(future_data.head())

        X_future_df = future_data[feature_cols].copy()
        for col, le in feature_encoders.items():
            X_future_df[col] = le.transform(X_future_df[col])

        X_future = sc.transform(X_future_df.values)
        future_data["Prediction"] = model.predict(X_future)

        st.success("Prediction completed 🎉")
        st.dataframe(future_data)

        st.download_button(
            "⬇️ Download Prediction CSV",
            future_data.to_csv(index=False),
            "customer_predictions.csv",
            "text/csv"
        )

# ============================
# FOOTER
# ============================
st.markdown("---")
st.markdown(
    "<p style='text-align:center;color:gray;'>"
    "Built with ❤️ using Streamlit & Scikit-learn<br>"
    "By Gajjela Manimegha Goud"
    "</p>",
    unsafe_allow_html=True
)



