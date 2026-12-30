import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler, LabelEncoder
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsRegressor, KNeighborsClassifier
from sklearn.svm import SVR, SVC
from sklearn.metrics import (
    mean_absolute_error, mean_squared_error, r2_score,
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix
)

st.set_page_config(page_title="Regression & Classification Dashboard", page_icon="🤖", layout="wide")

st.title("🤖 Machine Learning Dashboard")
st.caption("A single dashboard for Regression and Classification models.")

uploaded = st.file_uploader("Upload your dataset (CSV)", type=["csv"])

if uploaded is None:
    st.info("Upload a CSV file to start training your machine learning models.")
    st.markdown("""
    ### Models included

    | Regression | Classification |
    |---|---|
    | Linear Regression | Logistic Regression |
    | KNN Regressor | KNN Classifier |
    | Support Vector Regression (SVR) | Support Vector Machine (SVM) |
    """)
    st.stop()

try:
    df = pd.read_csv(uploaded)
except Exception as e:
    st.error(f"Unable to read CSV: {e}")
    st.stop()

if df.empty or len(df.columns) < 2:
    st.error("The dataset must have at least two columns and one row.")
    st.stop()

st.subheader("1. Dataset overview")
a, b, c = st.columns(3)
a.metric("Total rows", len(df))
b.metric("Total columns", len(df.columns))
c.metric("Missing values", int(df.isna().sum().sum()))
st.dataframe(df.head(10), use_container_width=True)

with st.expander("Dataset statistical summary"):
    st.dataframe(df.describe(include="all").transpose(), use_container_width=True)

reg_tab, cls_tab = st.tabs(["📈 Regression Models", "🎯 Classification Models"])

def prepare_data(data, target, task, test_percent):
    clean = data.dropna(subset=[target]).copy()
    X = clean.drop(columns=[target])
    y = clean[target]

    if X.empty:
        raise ValueError("Keep at least one input feature besides the target.")

    encoder = None
    if task == "Regression":
        y = pd.to_numeric(y, errors="coerce")
        valid = y.notna()
        X, y = X.loc[valid], y.loc[valid]
        if y.nunique() < 2:
            raise ValueError("Regression needs a numeric target with at least two different values.")
        model_names = ["Linear Regression", "KNN Regressor", "SVR"]
    else:
        if y.nunique() < 2:
            raise ValueError("Classification needs at least two different classes.")
        encoder = LabelEncoder()
        y = pd.Series(encoder.fit_transform(y.astype(str)), index=y.index, name=target)
        model_names = ["Logistic Regression", "KNN Classifier", "SVM Classifier"]

    if len(X) < 5:
        raise ValueError("Please provide at least 5 usable rows.")

    numeric = X.select_dtypes(include=["number"]).columns.tolist()
    categorical = [col for col in X.columns if col not in numeric]
    transformers = []

    if numeric:
        numeric_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="median")),
            ("scaler", StandardScaler())
        ])
        transformers.append(("numeric", numeric_pipe, numeric))

    if categorical:
        categorical_pipe = Pipeline([
            ("imputer", SimpleImputer(strategy="most_frequent")),
            ("onehot", OneHotEncoder(handle_unknown="ignore"))
        ])
        transformers.append(("categorical", categorical_pipe, categorical))

    preprocessor = ColumnTransformer(transformers=transformers)

    stratify = None
    if task == "Classification":
        counts = y.value_counts()
        if counts.min() >= 2 and int(len(y) * test_percent / 100) >= y.nunique():
            stratify = y

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_percent / 100,
        random_state=42, stratify=stratify
    )

    k = max(1, min(5, len(X_train)))
    if task == "Regression":
        models = {
            "Linear Regression": LinearRegression(),
            "KNN Regressor": KNeighborsRegressor(n_neighbors=k),
            "SVR": SVR(kernel="rbf", C=1.0, epsilon=0.1)
        }
    else:
        models = {
            "Logistic Regression": LogisticRegression(max_iter=2000),
            "KNN Classifier": KNeighborsClassifier(n_neighbors=k),
            "SVM Classifier": SVC(kernel="rbf", C=1.0)
        }

    return X_train, X_test, y_train, y_test, models, preprocessor, encoder

def model_section(task):
    st.markdown(f"### {task} workflow")
    target = st.selectbox(
        f"Select {task.lower()} target column",
        df.columns,
        index=len(df.columns) - 1,
        key=f"{task}_target"
    )
    test_percent = st.slider(
        "Test data (%)", 10, 40, 20, 5, key=f"{task}_split"
    )

    if task == "Regression":
        available = ["Linear Regression", "KNN Regressor", "SVR"]
        st.caption("Use a numerical target, such as price, marks, sales or temperature.")
    else:
        available = ["Logistic Regression", "KNN Classifier", "SVM Classifier"]
        st.caption("Use a categorical target, such as pass/fail, yes/no or disease class.")

    selected = st.multiselect(
        "Select models to train",
        available,
        default=available,
        key=f"{task}_models"
    )

    if st.button(f"Train {task} models", type="primary", use_container_width=True, key=f"train_{task}"):
        if not selected:
            st.warning("Select at least one model.")
            return

        try:
            X_train, X_test, y_train, y_test, models, preprocessor, label_encoder = prepare_data(
                df, target, task, test_percent
            )
        except Exception as e:
            st.error(str(e))
            return

        results, predictions, fitted = [], {}, {}
        progress = st.progress(0)

        for i, name in enumerate(selected):
            pipeline = Pipeline([
                ("preprocessing", preprocessor),
                ("model", models[name])
            ])
            try:
                pipeline.fit(X_train, y_train)
                pred = pipeline.predict(X_test)
                predictions[name] = pred
                fitted[name] = pipeline

                if task == "Regression":
                    mse = mean_squared_error(y_test, pred)
                    results.append({
                        "Model": name,
                        "MAE": mean_absolute_error(y_test, pred),
                        "MSE": mse,
                        "RMSE": np.sqrt(mse),
                        "R² Score": r2_score(y_test, pred)
                    })
                else:
                    results.append({
                        "Model": name,
                        "Accuracy": accuracy_score(y_test, pred),
                        "Precision": precision_score(y_test, pred, average="weighted", zero_division=0),
                        "Recall": recall_score(y_test, pred, average="weighted", zero_division=0),
                        "F1 Score": f1_score(y_test, pred, average="weighted", zero_division=0)
                    })
            except Exception as e:
                st.error(f"{name} could not be trained: {e}")
            progress.progress((i + 1) / len(selected))

        if not results:
            st.error("No model trained successfully.")
            return

        result_df = pd.DataFrame(results)
        st.markdown("### Model performance")
        st.dataframe(result_df, use_container_width=True)

        if task == "Regression":
            best = result_df.loc[result_df["RMSE"].idxmin(), "Model"]
            st.success(f"Best model by lowest RMSE: {best}")
            metric = st.selectbox("Comparison metric", ["RMSE", "MAE", "MSE", "R² Score"], key="reg_metric")
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.barplot(data=result_df, x="Model", y=metric, ax=ax)
            ax.set_title(f"Regression comparison: {metric}")
            ax.tick_params(axis="x", rotation=15)
            st.pyplot(fig)
            plt.close(fig)

            chosen = st.selectbox("Actual vs predicted model", list(fitted), key="reg_chosen")
            comparison = pd.DataFrame({
                "Actual": np.asarray(y_test),
                "Predicted": predictions[chosen]
            })
            st.dataframe(comparison.head(30), use_container_width=True)

            fig, ax = plt.subplots(figsize=(6, 5))
            ax.scatter(comparison["Actual"], comparison["Predicted"], alpha=0.7)
            low = min(comparison.min())
            high = max(comparison.max())
            ax.plot([low, high], [low, high], "--")
            ax.set_xlabel("Actual")
            ax.set_ylabel("Predicted")
            ax.set_title(f"Actual vs Predicted — {chosen}")
            st.pyplot(fig)
            plt.close(fig)
        else:
            best = result_df.loc[result_df["F1 Score"].idxmax(), "Model"]
            st.success(f"Best model by highest weighted F1 score: {best}")
            metric = st.selectbox("Comparison metric", ["Accuracy", "Precision", "Recall", "F1 Score"], key="cls_metric")
            fig, ax = plt.subplots(figsize=(8, 4))
            sns.barplot(data=result_df, x="Model", y=metric, ax=ax)
            ax.set_ylim(0, 1)
            ax.set_title(f"Classification comparison: {metric}")
            ax.tick_params(axis="x", rotation=15)
            st.pyplot(fig)
            plt.close(fig)

            chosen = st.selectbox("Confusion matrix model", list(fitted), key="cls_chosen")
            labels = np.unique(np.concatenate([np.asarray(y_test), np.asarray(predictions[chosen])]))
            cm = confusion_matrix(y_test, predictions[chosen], labels=labels)
            fig, ax = plt.subplots(figsize=(6, 5))
            sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax)
            ax.set_xlabel("Predicted class")
            ax.set_ylabel("Actual class")
            ax.set_title(f"Confusion Matrix — {chosen}")
            st.pyplot(fig)
            plt.close(fig)

            if label_encoder is not None:
                st.caption("Class labels: " + ", ".join(
                    f"{i} = {label}" for i, label in enumerate(label_encoder.classes_)
                ))

        st.markdown("### Download results")
        st.download_button(
            "Download model comparison CSV",
            result_df.to_csv(index=False).encode("utf-8"),
            file_name=f"{task.lower()}_model_comparison.csv",
            mime="text/csv",
            key=f"{task}_download_metrics"
        )

with reg_tab:
    model_section("Regression")

with cls_tab:
    model_section("Classification")

st.divider()
st.caption("Built with Python, Streamlit, Pandas, Scikit-learn and Matplotlib.")
