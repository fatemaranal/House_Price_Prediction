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
    
    total_rooms=st.number_input("total_rooms",min_value=1.0,
                             max_value=float(df["total_rooms"].max()),value=200.0)
    total_bedroom=st.number_input("total_bedrooms",
                                  min_value=1.0,
                                  max_value=float(df["total_bedrooms"].max()),
                                  value=20.0)
with col2:
    population=st.number_input("population",min_value=1.0,max_value=float(df["population"].max()),value=1000.0)
    households=st.number_input("households",min_value=1.0,max_value=float(df["households"].max()),value=350.0)
    median_income=st.number_input("median_income",min_value=1.0,max_value=float(df["median_income"].max()),value=4.0)
    ocean_proximity=st.selectbox("ocean_proximity",options=sorted(df["ocean_proximity"].dropna().unique()))
input_data=pd.DataFrame([{
   "longitude":longitude,"latitude":latitude,"housing_median_age":housing_medain_age,"total_rooms":total_rooms,
   "total_bedrooms":total_bedroom,"ocean_proximity":ocean_proximity,"population":population,"households":households,"median_income":median_income

}])
st.divider()
if st.button("predict house value",type="primary"):
    prediction=model.predict(input_data)[0]
    st.success("prediction completed")
    st.metric(label="Estimated median house price",value=f"${prediction:,.2f}")
    st.caption("this is a model estimate based on historical data")
    st.badge("California housingdata set")
st.divider()
st.subheader("Model performance comparison")
results=info["results"]
st.dataframe(results,use_container_width=True,hide_index=True)
st.bar_chart(results.set_index("model")["rmse"])
st.subheader("data set preview")
st.dataframe(df,use_container_width=True)










    

