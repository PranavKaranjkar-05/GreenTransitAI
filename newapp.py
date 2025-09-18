import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import GradientBoostingRegressor
import time

# --- Page Configuration ---
st.set_page_config(
    page_title="Urban Mobility Dashboard",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Data Loading & Preprocessing ---

# Add a city selector in the sidebar
city = st.sidebar.selectbox("Select a City to Analyze", ["London", "Seoul"])

@st.cache_data
def load_data(selected_city):
    """Loads the correct CSV file based on the city selection."""
    try:
        if selected_city == "Seoul":
            df = pd.read_csv('SeoulBikeData.csv', encoding='ISO-8859-1')
        elif selected_city == "London":
            df = pd.read_csv('london_merged.csv')
        return df
    except FileNotFoundError as e:
        st.error(f"Error: '{e.filename}' not found. Please make sure both datasets are in the correct directory.")
        return None

@st.cache_data
def preprocess_data(df, selected_city):
    """Standardizes the dataframe and ensures 'Hour' is handled correctly for each city."""
    if selected_city == "Seoul":
        df_processed = df.copy()
        # **THE FIX**: Explicitly rename all columns to a standard format.
        # This uses the original, correct 'Hour' column from the Seoul CSV.
        df_processed.rename(columns={
            'Date': 'Timestamp', 'Rented Bike Count': 'Demand', 'Hour': 'Hour',
            'Temperature(°C)': 'Temperature', 'Humidity(%)': 'Humidity', 'Wind speed (m/s)': 'WindSpeed',
            'Solar Radiation (MJ/m2)': 'SolarRadiation', 'Rainfall(mm)': 'Rainfall',
            'Snowfall (cm)': 'Snowfall'
        }, inplace=True)
        # We only need to parse the date part of the timestamp for other features.
        df_processed['Timestamp'] = pd.to_datetime(df_processed['Timestamp'], format='%d/%m/%Y')

    elif selected_city == "London":
        df_processed = pd.DataFrame()
        df_processed['Timestamp'] = pd.to_datetime(df['timestamp'])
        df_processed['Demand'] = df['cnt']
        df_processed['Temperature'] = df['t1']
        df_processed['Humidity'] = df['hum']
        df_processed['WindSpeed'] = df['wind_speed']
        
        # For London, we must DERIVE the 'Hour' from the full timestamp.
        df_processed['Hour'] = df_processed['Timestamp'].dt.hour
        
        # Standardize other categorical features to match Seoul's format
        season_map = {0: 'Winter', 1: 'Spring', 2: 'Summer', 3: 'Autumn'}
        df_processed['Seasons'] = df['season'].map(season_map)
        holiday_map = {0: 'No Holiday', 1: 'Holiday'}
        df_processed['Holiday'] = df['is_holiday'].map(holiday_map)
        weekend_map = {0: 'Yes', 1: 'No'}
        df_processed['Functioning Day'] = df['is_weekend'].map(weekend_map)
        
        # Add placeholders for columns that don't exist in the London dataset
        df_processed['SolarRadiation'] = 0
        df_processed['Rainfall'] = 0
        df_processed['Snowfall'] = 0

    # These features are derived from the date part for both datasets
    df_processed['DayOfWeek'] = df_processed['Timestamp'].dt.dayofweek
    df_processed['Month'] = df_processed['Timestamp'].dt.month
    df_processed['Year'] = df_processed['Timestamp'].dt.year
    
    return df_processed

@st.cache_resource
def train_model(_df):
    """Trains the model on a fully pre-processed dataframe."""
    df_model = _df.drop(['Timestamp'], axis=1)
    df_model = pd.get_dummies(df_model, columns=['Seasons', 'Holiday', 'Functioning Day'], drop_first=True)

    X = df_model.drop('Demand', axis=1)
    y = df_model['Demand']
    X_train, _, y_train, _ = train_test_split(X, y, test_size=0.2, random_state=42)
    
    gbr = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=5, random_state=42)
    gbr.fit(X_train, y_train)
    
    return gbr, X.columns

# --- Main App Logic ---
raw_df = load_data(city)
if raw_df is not None:
    df_initial = preprocess_data(raw_df.copy(), city)
    model, feature_names = train_model(df_initial.copy())
else:
    st.stop()

# --- Sidebar Prediction Tool ---
st.sidebar.header('Live Demand Prediction')

pred_hour = st.sidebar.slider('Hour of the Day', 0, 23, 17)
pred_temp = st.sidebar.slider('Temperature (°C)', -20.0, 40.0, 25.0, 0.5)
pred_humidity = st.sidebar.slider('Humidity (%)', 0, 100, 50)
pred_wind = st.sidebar.slider('Wind Speed (m/s)', 0.0, 10.0, 1.5, 0.1)
pred_season = st.sidebar.selectbox('Season', ['Spring', 'Summer', 'Autumn', 'Winter'])
pred_holiday = st.sidebar.radio('Holiday', ['No Holiday', 'Holiday'])
pred_functioning = st.sidebar.radio('Functioning Day', ['Yes', 'No'])

with st.sidebar:
    if st.button('Predict Demand', use_container_width=True):
        input_data = pd.DataFrame(0, index=[0], columns=feature_names)
        
        input_data['Hour'] = pred_hour
        input_data['Temperature'] = pred_temp
        input_data['Humidity'] = pred_humidity
        input_data['WindSpeed'] = pred_wind
        
        input_data['DayOfWeek'] = pd.Timestamp.now().dayofweek
        input_data['Month'] = pd.Timestamp.now().month
        input_data['Year'] = pd.Timestamp.now().year

        if 'SolarRadiation' in input_data.columns: input_data['SolarRadiation'] = 0
        if 'Rainfall' in input_data.columns: input_data['Rainfall'] = 0
        if 'Snowfall' in input_data.columns: input_data['Snowfall'] = 0
        
        if pred_season != 'Spring' and f'Seasons_{pred_season}' in input_data.columns:
            input_data[f'Seasons_{pred_season}'] = 1
        if pred_holiday == 'Holiday' and 'Holiday_Holiday' in input_data.columns:
            input_data['Holiday_Holiday'] = 1
        if pred_functioning == 'No' and 'Functioning Day_No' in input_data.columns:
            input_data['Functioning Day_No'] = 1
            
        prediction = model.predict(input_data)[0]

        with st.spinner('AI is crunching the numbers...'):
            time.sleep(1)
        st.success('Prediction Complete!')
        st.metric(
            label="Predicted Bike Demand",
            value=f"{max(0, int(prediction))} bikes",
            delta=f"{round((prediction / df_initial['Demand'].mean() - 1) * 100, 1)}% vs. avg",
            help="The delta shows the percentage difference from the average historical demand."
        )

# --- Dashboard Display ---
st.title(f"🚲 Mobility Dashboard: {city}")
st.markdown("---")

st.header("Interactive Data Exploration")

col1, col2 = st.columns(2)

with col1:
    st.subheader("Average Demand by Hour")
    fig, ax = plt.subplots(figsize=(10, 5))
    
    hourly_avg = df_initial.groupby('Hour')['Demand'].mean()
    sns.lineplot(x=hourly_avg.index, y=hourly_avg.values, ax=ax, color='#ff6347', lw=3)
    
    ax.axvline(x=pred_hour, color='red', linestyle='--', lw=2, label='Selected Hour')
    ax.legend()
    
    ax.set_title('Commute Peaks (Morning & Evening)')
    ax.set_ylabel('Average Rented Bikes')
    ax.set_xticks(range(0, 24, 2))
    st.pyplot(fig)

with col2:
    st.subheader("Demand vs. Temperature")
    fig, ax = plt.subplots(figsize=(10, 5))
    
    sns.scatterplot(data=df_initial, x='Temperature', y='Demand', alpha=0.2, ax=ax, color='#4682b4')
    
    ax.axvline(x=pred_temp, color='red', linestyle='--', lw=2, label='Selected Temp')
    ax.legend()

    ax.set_title('Higher Demand in Warmer Weather')
    st.pyplot(fig)
