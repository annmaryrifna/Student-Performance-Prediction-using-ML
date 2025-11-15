import pandas as pd
import numpy as np
import os
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, GridSearchCV
from sklearn.preprocessing import LabelEncoder
from imblearn.over_sampling import SMOTE
from sklearn.ensemble import RandomForestRegressor, GradientBoostingClassifier
from sklearn.metrics import mean_squared_error,mean_absolute_error, r2_score, accuracy_score, classification_report, confusion_matrix,roc_curve, auc
  

MODEL_DIR = "ml_model"
ANALYSIS_DIR = "data_analysis"
os.makedirs(MODEL_DIR, exist_ok=True)
os.makedirs(ANALYSIS_DIR, exist_ok=True)
DATA_PATH = "data/cleaned/cleaned_student.csv"


df = pd.read_csv(DATA_PATH)
print(f"Dataset shape: {df.shape}")
print("\nClass distribution:")
print(df['PassFail'].value_counts(normalize=True)) 

regression_target = "G3"
classification_target = "PassFail"


# Separate features
X = df.drop(columns=[regression_target, classification_target])
y_reg = df[regression_target]
y_clf = df[classification_target]


feature_columns = X.columns.tolist()
joblib.dump(feature_columns, os.path.join(MODEL_DIR, "feature_columns.pkl"))


# Train/Test Splits
# ============================
# Classification split
X_train_clf, X_test_clf, y_train_clf, y_test_clf = train_test_split(
    X, y_clf, test_size=0.2, stratify=y_clf, random_state=42
)
# Regression split
X_train_reg, X_test_reg, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42
)
print("\nFor Classification and Regression Split:")
print("Training set size:", X_train_reg.shape[0])
print("Testing set size:", X_test_reg.shape[0])

# Pass/Fail Distribution BEFORE
plt.figure(figsize=(6, 4))
sns.countplot(x=y_train_clf)
plt.title("Pass/Fail Distribution BEFORE Balancing")
plt.xlabel("PassFail")
plt.ylabel("Count")
plt.xticks([0, 1], ['Fail', 'Pass'])
plt.savefig(os.path.join(ANALYSIS_DIR, "passfail_before.png"))
plt.close()

# Gender Distribution
plt.figure(figsize=(8, 6))
sns.countplot(x='sex', hue='sex',data=df, palette='viridis')
plt.title('Distribution of Students by Sex', fontsize=16)
plt.xlabel('Sex', fontsize=12)
plt.ylabel('Number of Students', fontsize=12)
plt.savefig(os.path.join(ANALYSIS_DIR, "genderplot.png"))
plt.close()

# Age Distribution
plt.figure(figsize=(6, 4))
sns.histplot(df['age'], bins=10, kde=True)
plt.title("Age Distribution")
plt.xlabel("Age")
plt.ylabel("Count")
plt.savefig(os.path.join(ANALYSIS_DIR, "agedistribution.png"))
plt.close()


smote = SMOTE(random_state=42, k_neighbors=5)
X_train_clf_res, y_train_clf_res = smote.fit_resample(X_train_clf, y_train_clf)

# ============================
# REGRESSION (Random Forest - Optimized)
# ============================
print("\nTraining RandomForest Regressor with Hyperparameter Tuning...")
param_grid = {
    'n_estimators': [400, 500, 600],
    'max_depth': [6, 7, 8],                   
    'min_samples_split': [15, 18, 20],       
    'min_samples_leaf': [8, 10, 12],        
    'max_features': [0.5, 0.6, 0.7],        
    'bootstrap': [True] 
}
rf_regressor = RandomForestRegressor(random_state=42)
grid_search = GridSearchCV(
    estimator=rf_regressor,
    param_grid=param_grid,
    scoring='r2',
    cv=5,
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_reg, y_train_reg)

best_rf = grid_search.best_estimator_
joblib.dump(best_rf, os.path.join(MODEL_DIR, "regression_model.pkl"))
print("\nBest parameters:", grid_search.best_params_)
print("Best CV R²:", grid_search.best_score_)

# Predictions
y_train_pred = best_rf.predict(X_train_reg)
y_test_pred = best_rf.predict(X_test_reg)

# Evaluation
train_rmse = np.sqrt(mean_squared_error(y_train_reg, y_train_pred))
test_rmse = np.sqrt(mean_squared_error(y_test_reg, y_test_pred))
train_r2 = r2_score(y_train_reg, y_train_pred)
test_r2 = r2_score(y_test_reg, y_test_pred)

print("\nRegression Performance:")
print(f" Training RMSE: {train_rmse:.2f}, R²: {train_r2:.2f}")
print(f" Testing  RMSE: {test_rmse:.2f}, R²: {test_r2:.2f}")

print("\nRegression Results:")
mse = mean_squared_error(y_test_reg, y_test_pred)
rmse = np.sqrt(mse)
print(f" MSE: {mse:.2f}")
print(f" RMSE: {rmse:.2f}")
print(f" R2: {r2_score(y_test_reg, y_test_pred):.2f}")
print(f" MAE: {mean_absolute_error(y_test_reg, y_test_pred):.2f}")

# Scatter Plot of Actual vs Predicted
plt.figure(figsize=(6,4))
sns.scatterplot(x=y_test_reg, y=y_test_pred, color="blue")
plt.xlabel("Actual G3")
plt.ylabel("Predicted G3")
plt.title("Actual vs Predicted G3 (Regression)")
plt.plot([0,20],[0,20],'r--') 
plt.savefig(os.path.join(ANALYSIS_DIR, "Plot of Actual vs Predicted G3.png"))
plt.show()

residuals = y_test_reg - y_test_pred
plt.figure(figsize=(6,4))
sns.scatterplot(x=y_test_pred, y=residuals, color="orange")
plt.axhline(0, linestyle='--', color='r')
plt.xlabel("Predicted G3")
plt.ylabel("Residuals")
plt.title("Residual Plot (Predicted vs Error)")
plt.tight_layout()
plt.savefig(os.path.join(ANALYSIS_DIR, "Residual_Plot_G3.png"))
plt.close()

# ============================
# CLASSIFICATION (Gradient Boosting)
# ============================
print("\nTraining GradientBoosting Classifier with Hyperparameter Tuning...")
param_grid = {
    'n_estimators': [100,150, 200],
    'learning_rate': [0.02,0.03,0.05],
    'max_depth': [1,2],
    'min_samples_split': [10,20],
    'min_samples_leaf': [5, 10],
    'subsample': [0.7,0.8],
    'max_features': [0.8,'sqrt']
}

clf_model = GradientBoostingClassifier(random_state=42)
grid_search = GridSearchCV(
    estimator=clf_model,
    param_grid=param_grid,
    scoring='f1_weighted',
    cv=5,
    n_jobs=-1,
    verbose=1
)
grid_search.fit(X_train_clf_res, y_train_clf_res)
best_clf = grid_search.best_estimator_
joblib.dump(best_clf, os.path.join(MODEL_DIR, "classification_model.pkl"))
print("\nBest parameters:", grid_search.best_params_)
print("Best CV F1-score:", grid_search.best_score_)

y_clf_pred = best_clf.predict(X_test_clf)
print("\nClassification Results:")
print(f" Accuracy: {accuracy_score(y_test_clf, y_clf_pred):.4f}")
print(classification_report(y_test_clf, y_clf_pred))



train_acc = best_clf.score(X_train_clf_res, y_train_clf_res)
test_acc = best_clf.score(X_test_clf, y_test_clf)
print("\nModel Performance for Classification:")
print(f"Training Accuracy: {train_acc:.4f}")
print(f"Testing Accuracy: {test_acc:.4f}")


# Confusion Matrix
# ============================
cm = confusion_matrix(y_test_clf, y_clf_pred)
plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
plt.title("Pass/Fail Confusion Matrix (Optimized GradientBoosting)")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.savefig(os.path.join(ANALYSIS_DIR, "confusion_matrix.png"))
plt.close()

#ROC Curve & AUC ( binary classification)
#==========================================
y_prob = best_clf.predict_proba(X_test_clf)[:,1]
fpr, tpr, _ = roc_curve(y_test_clf, y_prob)
roc_auc = auc(fpr, tpr)
plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.2f}")
plt.plot([0,1], [0,1], 'r--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend(loc="lower right")
plt.savefig(os.path.join(ANALYSIS_DIR, "roc_curve.png"))
plt.close()

print("\n Training complete.")