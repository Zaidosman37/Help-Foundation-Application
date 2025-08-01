p
import streamlit as st
import numpy as np
import pandas as pd
import joblib

# First lets load the instances that were created.

with open("scaler.joblib","rb") as file:
    scale=joblib.load(file)

with open("pca.joblib","rb") as file:
    pca=joblib.load(file)

with open("final_model.joblib","rb") as file:
    model=joblib.load(file)

def prediction(input_list):

    scaled_input=scale.transform([input_list])
    pca_input=pca.transform(scaled_input)
    output=model.predict(pca_input)[0]

    if output==0:
        return "Developing"
    elif output==1:
        return "Developed"
    else:
        return "Underdeveloped"


def main():

    st.title("HELP NGO FOUNDATION")
    st.subheader("This application will give the status of a country based on the socio-economic and Health Factors.")

    gdp=st.text_input("Enter the gdp per population of a Country-->")
    inc=st.text_input("Enter the Per Capita Income of a Country-->")
    imp=st.text_input("Enter the Imports in terms of percent of GDP-->")
    exp=st.text_input("Enter the Exports in terms of percent of GDP-->")
    inf=st.text_input("Enter the inflation rate in the country (%)-->")

    hel=st.text_input("Enter the expenditure on health in terms % of GDP-->")
    ch_m=st.text_input("Enter the number of deaths per 1000 births for < 5 years-->")
    fer=st.text_input("Enter the avg children born to a woman in a country-->")
    lf=st.text_input("Enter the average life expectancy in a country-->")

    in_data=[ch_m,exp,hel,imp,inc,inf,lf,fer,gdp]

    if st.button("Predict"):
        response=prediction(in_data)
        st.success(response)

if __name__=="__main__":
    main()
