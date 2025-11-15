import joblib
import pandas as pd

reg_model = joblib.load("ml_model2/regression_modelfinal.pkl")
clf_model = joblib.load("ml_model2/classification_model.pkl")


selected_columns = [
    'sex','age','address','famsize','Pstatus','Medu','Fedu','Mjob','Fjob','reason',
    'guardian', 'traveltime','studytime','failures','schoolsup','famsup','paid',
    'activities','nursery','higher','internet','romantic','famrel','freetime',
    'goout','Dalc','Walc','health','absences', 'G1','G2']

mapping = {
    'sex': {'M': 1, 'F': 0},'address': {'U': 1, 'R': 0},
    'famsize': {'GT3': 1, 'LE3': 0},'Pstatus': {'T': 1, 'A': 0},
    'schoolsup': {'yes': 1, 'no': 0}, 'famsup': {'yes': 1, 'no': 0},
    'paid': {'yes': 1, 'no': 0}, 'activities': {'yes': 1, 'no': 0},
    'nursery': {'yes': 1, 'no': 0}, 'higher': {'yes': 1, 'no': 0},
    'internet': {'yes': 1, 'no': 0}, 'romantic': {'yes': 1, 'no': 0},
    'Mjob': {'teacher': 0, 'health': 1, 'services': 2, 'at_home': 3, 'other': 4},
    'Fjob': {'teacher': 0, 'health': 1, 'services': 2, 'at_home': 3, 'other': 4},
    'reason': {'home': 0, 'reputation': 1, 'course': 2, 'other': 3},
    'guardian': {'mother': 0, 'father': 1, 'other': 2}
}
input_data = []
for feature in selected_columns:
    value = input(f"Enter value for {feature}: ")
    if feature in mapping:
        value = mapping[feature].get(value, 0)
    else:
        value = float(value)
    input_data.append(value)
input_df = pd.DataFrame([input_data], columns=selected_columns)
g3_pred = reg_model.predict(input_df)[0]
pass_fail_pred = clf_model.predict(input_df)[0]
pass_fail_text = "Pass" if pass_fail_pred == 1 else "Fail"

print("\nPrediction Results:")
print(f" Predicted Final Grade (G3): {round(g3_pred)}")
print(f" Pass/Fail Status: {pass_fail_text}")

