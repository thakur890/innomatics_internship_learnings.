import streamlit as st
import pandas as pd
import joblib 
import sklearn

model = joblib.load('KNN_Heart.pkl')
scaler = joblib.load('scaler.pkl')
columns = joblib.load('columns.pkl')

st.title('Heart Stroke prediction by Lalit ❤️')
st.markdown('Provide the following details')

age = st.slider('Age',18,100,40)
sex = st.selectbox('SEX' , ['M' , 'F'])
chest_pain = st.selectbox('Chest Pain Type' , ['ATA' , 'NAP' , "TA" , 'ASY'])
resting_BP = st.number_input('Resting Blood Pressure(mm Hg)' , 80 ,200 , 120)
cholestrol = st.number_input('Cholestrol Level (mg/DL)' , 100 ,600 , 200)
fasting_bs = st.selectbox('Fasting Blood Sugar > 120 mg/DL' , ['0' , '1'])
resting_ecg = st.selectbox('Resting ECG' , ['Normal' , 'ST' , 'LVH'])
max_hr = st.slider('Max Heart Rate' , 60,220,150)
exercise_angine = st.selectbox('Exercise Induced Anglina' , ['Y' , 'N'])
oldpeak = st.slider('Old_peak (ST_Depression)' , 0.0 , 6.0 , 1.0)
st_slope = st.selectbox('ST Slope' , ['UP' , 'FLAT' , 'DOWN'])

if st.button('Predict'):
      # Create a raw input dictionary
    raw_input = {
        'Age': age,
        'RestingBP': resting_BP,
        'Cholesterol': cholestrol,
        'FastingBS': fasting_bs,
        'MaxHR': max_hr,
        'Oldpeak': oldpeak,
        'Sex_' + sex: 1,
        'ChestPainType_' + chest_pain: 1,
        'RestingECG_' + resting_ecg: 1,
        'ExerciseAngina_' + exercise_angine: 1,
        'ST_Slope_' + st_slope: 1
    }

   # Create input dataframe
    input_df = pd.DataFrame([raw_input])

    # Fill in missing columns with 0s
    for col in columns:
        if col not in input_df.columns:
            input_df[col] = 0

    # Reorder columns
    input_df = input_df[columns]

    # Scale the input
    scaled_input = scaler.transform(input_df)

    # Make prediction
    prediction = model.predict(scaled_input)[0]

    # Show result
    if prediction == 1:
        st.error("⚠️ High Risk of Heart Disease")
    else:
        st.success("✅ Low Risk of Heart Disease")