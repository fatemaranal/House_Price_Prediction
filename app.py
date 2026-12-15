import streamlit as st 
import pandas as  pd 
import joblib 
import os 

st.set_page_config(page_title="house price prediction",page_icon="🏠",layout="wide")
if not os.path.exists("Model/best_model.pkl"):
    st.error("Model not found first run python train.py")
    st.stop()




model=joblib.load("Model/best_model.pkl")
info=joblib.load("Model/model_info.pkl")
df=pd.read_csv("data/housing.csv")
st.title("house price prediction")
st.write("Enter housing and location details to get your house price"
         "the median house value")
st.info(f"selected machine learning model:{info['best_model_name']}")
st.divider()
st.subheader("Enter housing detail")
col1,col2=st.columns(2)
with col1:
    longitude=st.number_input(
        "Longitude",
        min_value=float(df["longitude"].min()),
        max_value=float(df["longitude"].max()),
        value=-119.0
        )

    latitude=st.number_input(
            "Latitude" ,min_value=float(df["latitude"].min()),
            max_value=float(df["latitude"].max()),
            value=36.0
            )

    housing_medain_age=st.number_input("housing_median_age",min_value=0.0,
                                    max_value=float(df["housing_median_age"].max()),
                                    value=20.0)
    
    total_rooms=st.number_input("total rooms",min_value=1.0,
                             max_value=float(df["total_rooms"].max()),value=200.0)
    total_bedroom=st.number_input("total_bedrooms",
                                  min_value=1.0,
                                  max_value=float(df["total_bedrooms"].max()),
                                  value=20.0)
with col2:
    population=st.number_input("population",min_value=1.0,max_value=float(df["population"].max()),value=1000.0)
    house_hold=st.number_input("house_hold",min_value=1.0,max_value=float(df["households"].max()),value=350.0)
    median_income=st.number_input("median_income",min_value=1.0,max_value=float(df["median_income"].max()),value=4.0)
    ocean_proximity=st.selectbox("ocean_proximity",options=sorted(df["ocean_proximity"].dropna().unique()))
input_data=pd.DataFrame([{
   "longitude":longitude,"latitude":latitude,"house_median_age":housing_medain_age,"total rooms":total_rooms,
   "toatal_bedrooms":total_bedroom,

}])


    

