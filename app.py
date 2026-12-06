import streamlit as st
import pandas as pd
import joblib
model=joblib.load('LogisticRregression_heart.pkl')
scaler=joblib.load('scaler_heart.pkl')
expected_columns=joblib.load('columns.pkl')

st.title("Heart Disease Prediction by Nishul")
st.markdown("Provide the following details")
age=st.slider("Age", 18, 100, 40)
sex=st.selectbox("Sex", ["Male", "Female"])
chest_pain=st.selectionbox("Chest pain type",["ATA","NAP","ASY","TA"])
resting_bp=st.number_input("Resting blood pressure (in mm Hg)", 80, 200, 120)
cholesterol=st.number_input("Cholesterol (in mg/dl)", 100, 600, 200)
fasting_bs=st.selectbox("Fasting blood sugar > 120 mg/dl", ["Yes", "No"])
rest_ecg=st.selectbox("Resting ECG", ["Normal", "ST", "LVH"])
max_hr=st.slider("Maximum heart rate", 60, 220, 150)
exercise_angina=st.selectbox("Exercise induced angina", ["Yes", "No"])
oldpeak=st.slider("Oldpeak (ST depression)", 0.0, 6.0, 1.0)
st_slope=st.selectbox("ST Slope", ["Up", "Flat", "Down"])

if st.button("Predict"):
    raw_input = ({
        'age': [age],
        'sex': [1 if sex == "Male" else 0],
        'FastingBS': [1 if fasting_bs == "Yes" else 0],
        'chest_pain': [chest_pain],
        'resting_bp': [resting_bp],
        'cholestrol': [cholesterol],
        'fbs': [1 if fasting_bs == "Yes" else 0],
        'restecg': [rest_ecg],
        'MaxHR': [max_hr],
        'exercise_angina': [1 if exercise_angina == "Yes" else 0],
        'oldpeak': [oldpeak],
        'slope': [st_slope]
    })

    input_df = pd.DataFrame(raw_input)
    for col in expected_columns:
        if col not in input_df.columns:
            input_df[col] = 0
    input_df = input_df[expected_columns]
    # input_scaled = scaler.transform(input_df)  
    prediction = model.predict(input_df) [0]

    if prediction == 1:
        st.error("High risk of heart attack")
    else:
        st.success("Low risk of heart attack")    

    
