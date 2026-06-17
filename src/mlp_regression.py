import os
import tkinter as tk
from tkinter import ttk, messagebox

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap
from sklearn.base import BaseEstimator, TransformerMixin
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import GridSearchCV, train_test_split
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler


# CUSTOM DATA CLEANER
# -------------------------------------------------------------------------
class DirtyDataCleaner(BaseEstimator, TransformerMixin):
    # This sklearn transformer cleans dirty input data before other preprocessing steps.
    # It matches the project report: dirty category labels, text missing values, and invalid numbers are fixed inside the pipeline.
    # The cleaner uses fixed rules, so the same rules are applied during training, testing, validation prediction, and user input prediction.
    # It does not create feature-crossing columns. The model keeps the six original inputs so SHAP can explain age, sex, bmi, children, smoker, and region directly.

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
class MLPRegressionApp:
    def __init__(self, root):
        self.root = root
        self.root.title("From Data to Dollars - MLP Insurance Charge Predictor")
        self.root.geometry("850x550")

        self.eval_metrics_text = "Metrics calculating..."
        self.shap_explainer = None
        self.shap_background_data = None

        self.load_and_tune_model()
        self.build_ui()

    def load_and_tune_model(self):
        try:
            print("Loading data, cleaning target values, and starting Grid Search...")

            data_path = find_data_file("insurance.csv")
            self.df = pd.read_csv(data_path)

            # Remove full duplicate rows before the train/test split.
            # This avoids repeated records giving the same client too much influence during training.
            self.df = self.df.drop_duplicates()

            # Clean the target column named charges.
            # Regular expression removes dollar signs, commas, and other non-numeric symbols before numeric conversion.
            cleaned_charges = self.df["charges"].astype(str).str.replace(r"[^\d.]", "", regex=True)
            self.df["charges"] = pd.to_numeric(cleaned_charges, errors="coerce")

            # Keep only rows with valid non-negative charges.
            # This is required for supervised regression and also safe for the log1p target transform used by the MLP.
            self.df = self.df.dropna(subset=["charges"])
            self.df = self.df[self.df["charges"] >= 0]

            X = self.df.drop("charges", axis=1)
            y = self.df["charges"]

            self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
                X,
                y,
                test_size=0.2,
                random_state=42
            )

            # Define the same six original input features used in the report: age, sex, bmi, children, smoker, and region.
            # Numerical and categorical columns need different preprocessing steps.
            self.numeric_features = ["age", "bmi", "children"]
            self.categorical_features = ["sex", "smoker", "region"]

            # SHAP explanations are reported on the original input columns, not on the one-hot encoded matrix.
            # This keeps the result easy to read, for example smoker, age, and bmi instead of artificial dummy columns.
            self.raw_feature_names = ["age", "sex", "bmi", "children", "smoker", "region"]

            numeric_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="median")),
                ("scaler", StandardScaler())
            ])

            categorical_transformer = Pipeline(steps=[
                ("imputer", SimpleImputer(strategy="most_frequent")),
                ("encoder", make_one_hot_encoder())
            ])

            self.preprocessor = ColumnTransformer(
                transformers=[
                    ("num", numeric_transformer, self.numeric_features),
                    ("cat", categorical_transformer, self.categorical_features)
                ]
            )

            # MLPRegressor learns the relationship between the processed inputs and insurance charges.
            # The target is wrapped with TransformedTargetRegressor because charges are right-skewed.
            # np.log1p compresses very large charges during training, and np.expm1 converts predictions back to dollar values.
            mlp_regressor = MLPRegressor(
                max_iter=2000,
                early_stopping=False,
                random_state=42
            )

            target_scaled_mlp = TransformedTargetRegressor(
                regressor=mlp_regressor,
                func=np.log1p,
                inverse_func=np.expm1
            )

            self.pipeline = Pipeline(steps=[
                ("cleaner", DirtyDataCleaner()),
                ("preprocessor", self.preprocessor),
                ("model", target_scaled_mlp)
            ])

            # GridSearchCV tests several MLP settings on the training data only.
            # CV=3 means the training data is split into three folds during tuning.
            # The model still learns only from the six original input features, without manual feature-crossing columns.
            param_grid = {
                "model__regressor__hidden_layer_sizes": [(32,), (64, 32), (32, 16), (64, 64)],
                "model__regressor__activation": ["relu", "tanh"],
                "model__regressor__learning_rate_init": [0.001, 0.005, 0.002, 0.003],
                "model__regressor__alpha": [0.0001, 0.01],
                "model__regressor__solver": ["adam"]
            }

            self.grid_search = GridSearchCV(
                self.pipeline,
                param_grid,
                cv=3,
                scoring="neg_mean_squared_error",
                n_jobs=-1
            )
            self.grid_search.fit(self.X_train, self.y_train)

            self.best_pipeline = self.grid_search.best_estimator_
            self.best_wrapped_model = self.best_pipeline.named_steps["model"]
            self.best_mlp = self.best_wrapped_model.regressor_

            print(f"Grid Search Complete! Best Parameters: {self.grid_search.best_params_}")

            # Evaluate the best tuned pipeline on the unseen 20% test set.
            # R2 shows explained variance, while RMSE, MAE, and MSE measure dollar prediction error.
            self.y_pred = self.best_pipeline.predict(self.X_test)

            mse = mean_squared_error(self.y_test, self.y_pred)
            rmse = np.sqrt(mse)
            mae = mean_absolute_error(self.y_test, self.y_pred)
            r2 = r2_score(self.y_test, self.y_pred)

            self.eval_metrics_text = (
                f"Model Evaluation (Test Set)\n"
                f"{'-' * 30}\n"
                f"R2 Score : {r2:.4f}\n"
                f"RMSE     : ${rmse:,.2f}\n"
                f"MAE      : ${mae:,.2f}\n"
                f"MSE      : {mse:,.0f}"
            )

        except Exception as e:
            messagebox.showerror("Data Error", f"Failed to initialize model: {str(e)}")

    def build_ui(self):
        input_frame = tk.Frame(self.root, padx=20, pady=20)
        input_frame.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)

        stats_frame = tk.Frame(self.root, padx=20, pady=20)
        stats_frame.pack(side=tk.RIGHT, fill=tk.Y, anchor="ne")

        # UI analytics and validation panel.
        # The buttons open the plots and the validation prediction table used in the presentation.
        tk.Label(
            stats_frame,
            text="MLP Analytics & Validation",
            font=("Helvetica", 12, "bold")
        ).pack(pady=(0, 10))

        tk.Button(
            stats_frame,
            text="Actual vs Predicted Plot",
            command=self.plot_scatter,
            bg="#e0e0e0",
            width=26
        ).pack(pady=5)

        tk.Button(
            stats_frame,
            text="Training Loss Curve",
            command=self.plot_loss_curve,
            bg="#e0e0e0",
            width=26
        ).pack(pady=5)

        tk.Button(
            stats_frame,
            text="SHAP Global Importance",
            command=self.plot_shap_importance,
            bg="#e0e0e0",
            width=26
        ).pack(pady=5)

        tk.Button(
            stats_frame,
            text="SHAP Current Input Contribution",
            command=self.plot_current_input_shap_contribution,
            bg="#e0e0e0",
            width=26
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

        ttk.Separator(stats_frame, orient="horizontal").pack(fill="x", pady=5)

        tk.Button(
            stats_frame,
            text="Predict Validation Dataset",
            command=self.predict_validation_data,
            bg="#4CAF50",
            fg="white",
            width=26,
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

        tk.Label(input_frame, text="Children (>=0):").grid(row=4, column=0, sticky="w", pady=5)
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
            values=["southwest", "southeast", "northwest", "northeast", "Southwest", "Southeast"],
            state="normal"
        ).grid(row=6, column=1, pady=5)

        predict_btn = tk.Button(
            input_frame,
            text="Predict Insurance Charge",
            command=self.predict_charge,
            bg="#FF9800",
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

    def create_input_dataframe_from_ui(self):
        # Check the UI input values before prediction.
        # The model expects the same six raw features used in training, so this method returns a one-row DataFrame with those columns.
        age = int(self.age_var.get())
        if not (0 <= age <= 120):
            raise ValueError("Age must be between 0 and 120.")

        bmi = float(self.bmi_var.get())
        if bmi <= 0:
            raise ValueError("BMI must be strictly greater than 0.")

        children = int(self.children_var.get())
        if children < 0:
            raise ValueError("Number of children cannot be negative.")

        return pd.DataFrame({
            "age": [age],
            "sex": [self.sex_var.get()],
            "bmi": [bmi],
            "children": [children],
            "smoker": [self.smoker_var.get()],
            "region": [self.region_var.get()]
        })

    def predict_charge(self):
        try:
            input_data = self.create_input_dataframe_from_ui()
            prediction = self.best_pipeline.predict(input_data)[0]
            self.result_label.config(text=f"Estimated Charge: ${prediction:,.2f}")

        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
        except Exception as e:
            messagebox.showerror("Prediction Error", f"Failed to make prediction: {str(e)}")

    def predict_validation_data(self):
        # Load validation_dataset.csv, generate predicted charges, and show them in a table.
        # The validation file has no charges column, so it is used only for prediction output, not for R2, RMSE, MAE, or MSE.
        try:
            val_path = find_data_file("validation_dataset.csv")
            val_df = pd.read_csv(val_path)

            predictions = self.best_pipeline.predict(val_df)
            val_df["Predicted_Charge_($)"] = np.round(predictions, 2)

            table_window = tk.Toplevel(self.root)
            table_window.title("Validation Dataset Predictions")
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
                width = 150 if col == "Predicted_Charge_($)" else 100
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
        # Draw the Actual vs Predicted plot for the test set.
        # Points close to the red diagonal line mean the predicted charge is close to the real charge.
        plt.figure(figsize=(8, 6))
        plt.scatter(self.y_test, self.y_pred, alpha=0.6, color="orange")
        plt.plot(
            [self.y_test.min(), self.y_test.max()],
            [self.y_test.min(), self.y_test.max()],
            "r--",
            lw=2
        )
        plt.xlabel("Actual Charges ($)")
        plt.ylabel("Predicted Charges ($)")
        plt.title("MLP: Actual vs Predicted (Test Set)")
        plt.grid(True)
        plt.show()

    def plot_loss_curve(self):
        # Draw the MLP training loss curve.
        # The loss value should fall and then become stable if the neural network is learning properly.
        plt.figure(figsize=(8, 6))

        if hasattr(self.best_mlp, "loss_curve_"):
            plt.plot(self.best_mlp.loss_curve_, color="green", lw=2)
            plt.xlabel("Epochs (Iterations)")
            plt.ylabel("Loss")
            plt.title("MLP Training Loss Curve (Best Estimator)")
            plt.grid(True)
            plt.show()
        else:
            messagebox.showinfo(
                "Solver Information",
                "The selected solver does not support loss curve tracking."
            )

    def predict_raw_features_for_shap(self, X_input):
        # Prediction function used by SHAP KernelExplainer.
        # SHAP sends many sampled versions of the input data to this function.
        # The function converts those samples back to the six original feature columns and then uses the full fitted pipeline.
        # This means cleaning, imputation, scaling, one-hot encoding, log-target inverse conversion, and dollar prediction all stay inside the model pipeline.
        if isinstance(X_input, pd.DataFrame):
            X_df = X_input.copy()
        else:
            X_df = pd.DataFrame(X_input, columns=self.raw_feature_names)

        # Keep only the expected raw feature columns in the original order.
        # This prevents SHAP samples from being sent to the model with missing or extra columns.
        X_df = X_df[self.raw_feature_names]
        return self.best_pipeline.predict(X_df)

    def get_shap_explainer(self):
        # Create and reuse the SHAP explainer.
        # SHAP stands for SHapley Additive exPlanations.
        # Its idea comes from Shapley values: each feature is treated like a player, and the prediction is the team result.
        # SHAP estimates how much the prediction changes when a feature is added to different feature groups.
        # The expected value is the baseline prediction from the background data.
        # A positive SHAP value pushes the insurance charge higher than the baseline.
        # A negative SHAP value pushes the charge lower than the baseline.
        # KernelExplainer is model-agnostic, so it can explain the MLP pipeline even though the neural network is not a simple linear formula.
        if self.shap_explainer is None:
            background_size = min(50, len(self.X_train))
            self.shap_background_data = (
                self.X_train[self.raw_feature_names]
                .sample(n=background_size, random_state=42)
                .reset_index(drop=True)
            )

            # Use a small background sample to represent the normal prediction baseline.
            # KernelExplainer changes feature values in sampled coalitions and calls the prediction wrapper many times.
            # It is applied to raw input features, so the explanation stays at the level of smoker, age, bmi, children, region, and sex.
            # This also avoids explaining artificial one-hot columns such as smoker_yes and smoker_no.
            self.shap_explainer = shap.KernelExplainer(
                self.predict_raw_features_for_shap,
                self.shap_background_data
            )

        return self.shap_explainer

    @staticmethod
    def normalize_shap_values(shap_values):
        # Put SHAP output into a normal 2D shape: rows are samples and columns are original features.
        # Different SHAP versions may return lists or 3D arrays, so this helper makes the later plotting code stable.
        if isinstance(shap_values, list):
            shap_values = shap_values[0]

        shap_array = np.asarray(shap_values)

        if shap_array.ndim == 3:
            shap_array = shap_array[:, :, 0]

        if shap_array.ndim == 1:
            shap_array = shap_array.reshape(1, -1)

        return shap_array

    @staticmethod
    def format_feature_value(value):
        # Format one input value for labels in the local SHAP chart.
        # Numbers are rounded and missing values are shown as "missing".
        if pd.isna(value):
            return "missing"

        if isinstance(value, (float, np.floating)):
            return f"{value:.2f}"

        return str(value)

    def plot_shap_importance(self):
        # Plot global SHAP importance for the original input features.
        # This is a global explanation because it averages the absolute SHAP values over many test records.
        # A larger mean absolute SHAP value means the feature changes model predictions more strongly overall.
        # The plot should show the main risk drivers described in the report, especially smoker, age, and bmi.
        try:
            explainer = self.get_shap_explainer()

            X_explain = (
                self.X_test[self.raw_feature_names]
                .iloc[:100]
                .reset_index(drop=True)
            )
            shap_values = explainer.shap_values(X_explain)
            shap_array = self.normalize_shap_values(shap_values)

            importance_series = pd.Series(
                np.mean(np.abs(shap_array), axis=0),
                index=self.raw_feature_names
            ).sort_values(ascending=True)

            plt.figure(figsize=(8, 6))
            plt.barh(importance_series.index, importance_series.values)
            plt.xlabel("mean(|SHAP value|) in dollars")
            plt.ylabel("Original input feature")
            plt.title("Global SHAP Feature Importance (Original Features)")
            plt.tight_layout()
            plt.show()

        except Exception as e:
            messagebox.showerror("SHAP Error", f"Failed to calculate SHAP values: {str(e)}")

    def plot_current_input_shap_contribution(self):
        # Plot local SHAP values for the current UI input.
        # This explains one specific prediction, not the whole model.
        # Each bar shows how one feature value moves the prediction away from the SHAP baseline.
        # A negative bar does not mean the feature is useless. It only means this value lowers this one prediction.
        try:
            input_data = self.create_input_dataframe_from_ui()
            prediction = self.best_pipeline.predict(input_data)[0]

            explainer = self.get_shap_explainer()
            shap_values = explainer.shap_values(input_data[self.raw_feature_names])
            shap_array = self.normalize_shap_values(shap_values)

            contribution_series = pd.Series(
                shap_array[0],
                index=self.raw_feature_names
            )

            label_map = {
                feature: f"{feature} = {self.format_feature_value(input_data.iloc[0][feature])}"
                for feature in self.raw_feature_names
            }

            contribution_series = contribution_series.reindex(
                contribution_series.abs().sort_values(ascending=True).index
            )
            contribution_series.index = [label_map[feature] for feature in contribution_series.index]

            expected_value = explainer.expected_value
            if isinstance(expected_value, list):
                expected_value = expected_value[0]
            expected_value = float(np.asarray(expected_value).reshape(-1)[0])

            plt.figure(figsize=(9, 6))
            plt.barh(contribution_series.index, contribution_series.values)
            plt.axvline(0, color="black", linewidth=1)
            plt.xlabel("SHAP contribution to this prediction ($)")
            plt.ylabel("Current input value")
            plt.title(
                "Local SHAP Contributions for Current Input\n"
                f"Base: ${expected_value:,.2f} | Prediction: ${prediction:,.2f}"
            )
            plt.tight_layout()
            plt.show()

        except ValueError as e:
            messagebox.showerror("Input Error", str(e))
        except Exception as e:
            messagebox.showerror("SHAP Error", f"Failed to calculate SHAP values: {str(e)}")


if __name__ == "__main__":
    root = tk.Tk()
    app = MLPRegressionApp(root)
    root.mainloop()
