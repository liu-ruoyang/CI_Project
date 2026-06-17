import os
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# CUSTOM DATA CLEANER
# -------------------------------------------------------------------------
class DirtyDataCleaner(BaseEstimator, TransformerMixin):
    # This sklearn transformer cleans dirty input data before preprocessing.
    # It is aligned with the MLP version so the baseline model is compared fairly.
    # The cleaner fixes category spelling, text missing values, and invalid numbers, but it does not create extra engineered features.

    def fit(self, X, y=None):
        return self

    @staticmethod
    def clean_category(series, mapping=None):
        # Normalize one categorical column before one-hot encoding.
        # The method changes text to lowercase, removes extra spaces, and maps known variants such as M to male or Y to yes.
        # Text values that mean missing data are changed back to np.nan so SimpleImputer can fill them later.
        cleaned = series.astype(str).str.lower().str.strip()

        # Convert common text forms of missing data back to real NaN.
        # This lets the imputer fill them in a controlled way later.
        cleaned = cleaned.replace({
            "nan": np.nan,
            "none": np.nan,
            "null": np.nan,
            "": np.nan
        })

        if mapping is not None:
            cleaned = cleaned.replace(mapping)

        return cleaned

    def transform(self, X):
        X_clean = X.copy()

        # Standardize sex values so different forms mean the same category.
        # Examples: M and man become male; F and woman become female.
        if "sex" in X_clean.columns:
            X_clean["sex"] = self.clean_category(
                X_clean["sex"],
                mapping={
                    "m": "male",
                    "man": "male",
                    "f": "female",
                    "woman": "female"
                }
            )

        # Standardize smoker values so Y and N match yes and no.
        if "smoker" in X_clean.columns:
            X_clean["smoker"] = self.clean_category(
                X_clean["smoker"],
                mapping={
                    "y": "yes",
                    "n": "no"
                }
            )

        # Standardize region names by using lowercase text and removing extra spaces.
        if "region" in X_clean.columns:
            X_clean["region"] = self.clean_category(X_clean["region"])

        # Convert numerical columns safely.
        # Values outside the valid project ranges are not deleted here; they are marked as missing for later imputation.
        if "age" in X_clean.columns:
            X_clean["age"] = pd.to_numeric(X_clean["age"], errors="coerce")
            X_clean.loc[(X_clean["age"] < 0) | (X_clean["age"] > 120), "age"] = np.nan

        if "bmi" in X_clean.columns:
            X_clean["bmi"] = pd.to_numeric(X_clean["bmi"], errors="coerce")
            X_clean.loc[X_clean["bmi"] <= 0, "bmi"] = np.nan

        if "children" in X_clean.columns:
            X_clean["children"] = pd.to_numeric(X_clean["children"], errors="coerce")
            X_clean.loc[X_clean["children"] < 0, "children"] = np.nan

        return X_clean


# HELPER FUNCTIONS
# -------------------------------------------------------------------------
def make_one_hot_encoder():
    # Create OneHotEncoder for categorical features.
    # handle_unknown="ignore" lets the app predict new data even if a category not seen in training appears.
    # The try/except keeps the code working with both newer and older scikit-learn versions.
    try:
        return OneHotEncoder(handle_unknown="ignore", sparse_output=False)
    except TypeError:
        return OneHotEncoder(handle_unknown="ignore", sparse=False)


def find_data_file(filename):
    # Search for a CSV file in the common project folders.
    # This supports the report structure where datasets may be stored in a data folder.
    # It also supports running the script in the same folder as the CSV files.
    current_dir = os.path.dirname(os.path.abspath(__file__))
    candidate_paths = [
        os.path.join(current_dir, "..", "data", filename),
        os.path.join(current_dir, "data", filename),
        os.path.join(current_dir, filename)
    ]

    for path in candidate_paths:
        if os.path.exists(path):
            return path

    raise FileNotFoundError(f"Could not find '{filename}' in the expected project folders.")


# MAIN APPLICATION CLASS
# -------------------------------------------------------------------------
class LinearRegressionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("From Data to Dollars - Linear Regression Predictor (Baseline)")
        self.root.geometry("850x550")

        self.eval_metrics_text = "Metrics calculating..."

        self.load_and_train_model()
        self.build_ui()

    def load_and_train_model(self):
        # Load insurance.csv, clean the target, build the preprocessing pipeline, and train Linear Regression.
        # Linear Regression is the simple baseline model in the project, so there is no target log transform and no hyperparameter search here.
        try:
            print("Loading data, cleaning target values, and training Linear Regression...")

            data_path = find_data_file("insurance.csv")
            self.df = pd.read_csv(data_path)

            # Remove full duplicate rows before the train/test split.
            # This avoids repeated records giving the same client too much influence during training.
            self.df = self.df.drop_duplicates()

            # Clean the target column named charges.
            # Regular expression removes dollar signs, commas, and other non-numeric symbols before numeric conversion.
            cleaned_charges = self.df["charges"].astype(str).str.replace(r"[^\d.]", "", regex=True)
            self.df["charges"] = pd.to_numeric(cleaned_charges, errors="coerce")

            initial_len = len(self.df)

            # Keep only rows with valid non-negative charges.
            # Supervised regression needs a real target value for every training row.
            self.df = self.df.dropna(subset=["charges"])
            self.df = self.df[self.df["charges"] >= 0]

            dropped_rows = initial_len - len(self.df)
            if dropped_rows > 0:
                print(f"[Baseline LR] Dropped {dropped_rows} rows with missing or invalid target charges.")

            X = self.df.drop("charges", axis=1)
            y = self.df["charges"]

            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            self.numeric_features = ["age", "bmi", "children"]
            self.categorical_features = ["sex", "smoker", "region"]

            numeric_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])

            categorical_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", make_one_hot_encoder())
            ])

            preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_transformer, self.numeric_features),
                    ("cat", categorical_transformer, self.categorical_features)
                ]
            )

            # Linear Regression is kept as the baseline model described in the report.
            # It learns a linear and additive relationship after imputation, scaling, and one-hot encoding.
            # The cleaning and preprocessing are aligned with MLP so the model comparison is fair.
            self.pipeline = Pipeline(steps=[
                ("cleaner", DirtyDataCleaner()),
                ("preprocessor", preprocessor),
                ("regressor", LinearRegression())
            ])

            self.pipeline.fit(self.X_train, self.y_train)

            # Evaluate the baseline model on the unseen 20% test set.
            # R2 shows explained variance, while RMSE, MAE, and MSE measure dollar prediction error.
            self.y_pred = self.pipeline.predict(self.X_test)

            mse = mean_squared_error(self.y_test, self.y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, self.y_pred)
            r2 = r2_score(self.y_test, self.y_pred)

            self.eval_metrics_text = (
                f"Model Evaluation (Test Set)\n"
                f"{'-' * 30}\n"
                f"R² Score : {r2:.4f}\n"
                f"RMSE     : ${rmse:,.2f}\n"
                f"MAE      : ${mae:,.2f}\n"
                f"MSE      : {mse:,.0f}"
            )

        except Exception as e:
            messagebox.showerror("Data Error", f"Failed to load or train data: {str(e)}")

    def build_ui(self):
        # Build the Tkinter interface for input, prediction, test-set metrics, and validation-set output.
        input_frame = tk.Frame(self.root, padx=20, pady=20)
        input_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        stats_frame = tk.Frame(self.root, padx=20, pady=20)
        stats_frame.pack(side=tk.RIGHT, fill=tk.Y, anchor="ne")

        # UI statistics and validation panel.
        # The button opens the Actual vs Predicted plot used to visually check the baseline result.
        tk.Label(
            stats_frame,
            text="Statistics & Validation",
            font=("Helvetica", 12, "bold")
        ).pack(pady=(0, 10))

        tk.Button(
            stats_frame,
            text="Actual vs Predicted",
            command=self.plot_scatter,
            bg="#e0e0e0",
            width=22
        ).pack(pady=5)

        # Display test-set metrics so LR and MLP can be compared using the same measures.
        metrics_label = tk.Label(
            stats_frame,
            text=self.eval_metrics_text,
            font=("Courier", 10),
            justify=tk.LEFT,
            bg="#f4f4f4",
            relief="sunken",
            padx=10,
            pady=10
        )
        metrics_label.pack(pady=10, fill="x")

        ttk.Separator(stats_frame, orient="horizontal").pack(fill="x", pady=10)

        tk.Button(
            stats_frame,
            text="Predict Validation Dataset",
            command=self.predict_validation_data,
            bg="#4CAF50",
            fg="white",
            width=22,
            font=("Helvetica", 9, "bold")
        ).pack(pady=5)

        # User input section.
        # These fields match the six original dataset features.
        tk.Label(
            input_frame,
            text="Client Information Input",
            font=("Helvetica", 14, "bold")
        ).grid(row=0, column=0, columnspan=2, pady=(0, 15), sticky="w")

        tk.Label(input_frame, text="Age (0-120):").grid(row=1, column=0, sticky="w", pady=5)
        self.age_var = tk.StringVar(value="25")
        tk.Entry(input_frame, textvariable=self.age_var).grid(row=1, column=1, pady=5)

        tk.Label(input_frame, text="Sex:").grid(row=2, column=0, sticky="w", pady=5)
        self.sex_var = tk.StringVar(value="male")
        ttk.Combobox(
            input_frame,
            textvariable=self.sex_var,
            values=["male", "female", "man", "woman", "M", "F"],
            state="normal"
        ).grid(row=2, column=1, pady=5)

        tk.Label(input_frame, text="BMI (>0):").grid(row=3, column=0, sticky="w", pady=5)
        self.bmi_var = tk.StringVar(value="25.5")
        tk.Entry(input_frame, textvariable=self.bmi_var).grid(row=3, column=1, pady=5)

        tk.Label(input_frame, text="Children (≥0):").grid(row=4, column=0, sticky="w", pady=5)
        self.children_var = tk.StringVar(value="0")
        tk.Entry(input_frame, textvariable=self.children_var).grid(row=4, column=1, pady=5)

        tk.Label(input_frame, text="Smoker:").grid(row=5, column=0, sticky="w", pady=5)
        self.smoker_var = tk.StringVar(value="no")
        ttk.Combobox(
            input_frame,
            textvariable=self.smoker_var,
            values=["yes", "no", "Y", "N"],
            state="normal"
        ).grid(row=5, column=1, pady=5)

        tk.Label(input_frame, text="Region:").grid(row=6, column=0, sticky="w", pady=5)
        self.region_var = tk.StringVar(value="southwest")
        ttk.Combobox(
            input_frame,
            textvariable=self.region_var,
            values=["southwest", "southeast", "northwest", "northeast", "Southeast"],
            state="normal"
        ).grid(row=6, column=1, pady=5)

        predict_btn = tk.Button(
            input_frame,
            text="Predict Insurance Charge (LR)",
            command=self.predict_charge,
            bg="#2196F3",
            fg="white",
            font=("Helvetica", 10, "bold")
        )
        predict_btn.grid(row=7, column=0, columnspan=2, pady=20, sticky="we")

        self.result_label = tk.Label(
            input_frame,
            text="Estimated Charge: $0.00",
            font=("Helvetica", 12, "bold"),
            fg="blue"
        )
        self.result_label.grid(row=8, column=0, columnspan=2, sticky="w")

    def predict_charge(self):
        # Collect user input and predict the insurance charge with the fitted LR pipeline.
        # The user input uses the same six raw features as the training data.
        try:
            age = int(self.age_var.get())
            if not (0 <= age <= 120):
                messagebox.showwarning("Validation Error", "Age must be between 0 and 120.")
                return

            bmi = float(self.bmi_var.get())
            if bmi <= 0:
                messagebox.showwarning("Validation Error", "BMI must be strictly greater than 0.")
                return

            children = int(self.children_var.get())
            if children < 0:
                messagebox.showwarning("Validation Error", "Number of children cannot be negative.")
                return

            input_data = pd.DataFrame({
                "age": [age],
                "sex": [self.sex_var.get()],
                "bmi": [bmi],
                "children": [children],
                "smoker": [self.smoker_var.get()],
                "region": [self.region_var.get()]
            })

            prediction = self.pipeline.predict(input_data)[0]
            self.result_label.config(text=f"Estimated Charge: ${prediction:,.2f}")

        except ValueError:
            messagebox.showerror(
                "Input Error",
                "Please enter valid numerical values for Age, BMI, and Children."
            )

    def predict_validation_data(self):
        # Load validation_dataset.csv, generate LR predicted charges, and show them in a table.
        # The validation file has no charges column, so it is used only for prediction output, not for R2, RMSE, MAE, or MSE.
        try:
            val_path = find_data_file("validation_dataset.csv")
            val_df = pd.read_csv(val_path)

            predictions = self.pipeline.predict(val_df)
            val_df["LR_Predicted_Charge_($)"] = np.round(predictions, 2)

            table_window = tk.Toplevel(self.root)
            table_window.title("Validation Dataset - Linear Regression Predictions")
            table_window.geometry("800x400")

            columns = list(val_df.columns)
            tree = ttk.Treeview(table_window, columns=columns, show="headings")

            vsb = ttk.Scrollbar(table_window, orient="vertical", command=tree.yview)
            hsb = ttk.Scrollbar(table_window, orient="horizontal", command=tree.xview)
            tree.configure(yscrollcommand=vsb.set, xscrollcommand=hsb.set)

            tree.grid(column=0, row=0, sticky="nsew")
            vsb.grid(column=1, row=0, sticky="ns")
            hsb.grid(column=0, row=1, sticky="ew")
            table_window.grid_columnconfigure(0, weight=1)
            table_window.grid_rowconfigure(0, weight=1)

            for col in columns:
                tree.heading(col, text=col)
                width = 160 if col == "LR_Predicted_Charge_($)" else 100
                tree.column(col, width=width, anchor=tk.CENTER)

            for _, row in val_df.iterrows():
                tree.insert("", tk.END, values=list(row))

        except FileNotFoundError:
            messagebox.showerror(
                "File Error",
                "Could not find 'validation_dataset.csv' in the expected project folders."
            )
        except Exception as e:
            messagebox.showerror("Error", f"Failed to predict validation set: {str(e)}")

    def plot_scatter(self):
        # Draw the Actual vs Predicted plot for the LR test set.
        # Points close to the red diagonal line mean the predicted charge is close to the real charge.
        plt.figure(figsize=(8, 6))
        plt.scatter(self.y_test, self.y_pred, alpha=0.6, color="blue")
        plt.plot(
            [self.y_test.min(), self.y_test.max()],
            [self.y_test.min(), self.y_test.max()],
            "r--",
            lw=2
        )
        plt.xlabel("Actual Charges ($)")
        plt.ylabel("Predicted Charges ($)")
        plt.title("Linear Regression: Actual vs Predicted (Test Set)")
        plt.grid(True)
        plt.show()


if __name__ == "__main__":
    root = tk.Tk()
    app = LinearRegressionApp(root)
    root.mainloop()
