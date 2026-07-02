import pandas as pd
import streamlit as st
import joblib

#load the files
model=joblib.load('titanic_model.pkl')  
scaler=joblib.load('scaler.pkl')    
encoder=joblib.load('titanic_encoder.pkl')  
feature_names=joblib.load('feature_names.pkl')

#streamlit application title
st.title('Titanic Survival Prediction')
st.write('This app predicts whether a passenger survived the Titanic disaster based on their features.')
st.write('Please enter the passenger details below:')

#inputs
pclass = st.selectbox('Passenger Class', options=[1, 2, 3])
age = st.number_input('Age', min_value=0, max_value=100, value=25)
sex = st.selectbox('Sex', options=['male', 'female'])
sibsp = st.number_input('Number of Siblings/Spouses Aboard', min_value=0, value=0)
parch = st.number_input('Number of Parents/Children Aboard', min_value=0, value=0)
fare = st.slider('Fare', min_value=0.0, max_value=100.0, value=10.0)
embarked = st.selectbox('Port of Embarkation', options=['S', 'C', 'Q'])
predict_clicked = st.button('Predict Survival')

if predict_clicked:
    #encoding categorical features the same way they were encoded during training
    sex_encoded = encoder.transform([sex])[0]
    embarked_q = 1 if embarked == 'Q' else 0
    embarked_s = 1 if embarked == 'S' else 0

    #creating a dataframe for the input data
    input_data=pd.DataFrame([[pclass,sex_encoded,age,sibsp,parch,fare,embarked_q,embarked_s]], columns=feature_names)

    #scaling the input features
    input_data_scaled=scaler.transform(input_data)

    #making the prediction
    prediction=model.predict(input_data_scaled)[0]

    #displaying the prediction
    st.write('Prediction: ', 'Survived' if prediction == 1 else 'Did Not Survive')

