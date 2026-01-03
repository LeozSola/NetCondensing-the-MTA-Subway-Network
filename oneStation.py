import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from datetime import datetime
from tqdm import tqdm
import random

# Enable progress bar for pandas operations (if needed)
tqdm.pandas()

# File path to your downloaded MTA turnstile CSV (update with your file path)
FILE_PATH = 'Data/Older/MTA_Subway_Turnstile_Usage_Data__2022.csv'

def load_data(filepath):
    """Load the CSV file into a DataFrame."""
    print(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    print("Data loaded. Shape:", df.shape)
    return df

def preprocess_data(df):
    """Perform initial preprocessing of the dataset.
    
    Steps:
      - Combine 'Date' and 'Time' into a single datetime column ('DATETIME').
      - Sort by ['Unit', 'DATETIME'].
    """
    print("Starting preprocessing...")
    print("Converting Date and Time columns into DATETIME...")
    df['DATETIME'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    print("Sorting data by Unit and DATETIME...")
    df.sort_values(by=['Unit', 'DATETIME'], inplace=True)
    print("Preprocessing complete. Sample data:")
    print(df.head())
    return df

def compute_daily_station_entries(df):
    """
    For each turnstile (identified by the unique combination of 'Unit', 'C/A', and 'SCP')
    and day, take the last reading of that day (the row with the maximum DATETIME).
    Then, for each station (using the 'Unit' as the station ID), sum these final cumulative 
    'Entries' across all turnstiles and compute the daily net change from the previous day.
    """
    print("Computing daily station entries using last readings for each turnstile...")
    # Create a 'day' column as a date (not datetime)
    df['day'] = df['DATETIME'].dt.date

    # Instead of groupby.apply (which can be memory intensive), sort by DATETIME and take the last row of each group.
    daily_last = df.sort_values('DATETIME').groupby(['Unit', 'C/A', 'SCP', 'day'], as_index=False).tail(1)
    
    # For each station (Unit) and day, sum the cumulative 'Entries' (the last reading of each turnstile).
    station_daily = daily_last.groupby(['Unit', 'day'], as_index=False)['Entries'].sum()
    
    # For each station, compute the daily difference in the aggregated cumulative value.
    station_daily['daily_diff'] = station_daily.groupby('Unit')['Entries'].diff().fillna(0)
    
    print("Daily station entries computed. Sample:")
    print(station_daily.head())
    return station_daily

def visualize_station_daily_diff(station_daily):
    """Randomly choose one station (by 'Unit') and plot its daily net entrance change,
    after removing far outliers using the IQR method.
    
    The graph displays the day-to-day difference (net gain) of total entries.
    """
    print("Starting station-level daily visualization...")
    # Randomly choose one station (by 'Unit')
    units = station_daily['Unit'].unique()
    chosen_unit = random.choice(units)
    print(f"Chosen station (Unit): {chosen_unit}")
    
    # Filter for the chosen station
    station_data = station_daily[station_daily['Unit'] == chosen_unit].copy()
    
    # Convert the 'day' column back to datetime for plotting.
    station_data['day'] = pd.to_datetime(station_data['day'])
    station_data.sort_values(by='day', inplace=True)
    
    # Remove outliers from the daily differences using the IQR method.
    Q1 = station_data['daily_diff'].quantile(0.25)
    Q3 = station_data['daily_diff'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    filtered_data = station_data[(station_data['daily_diff'] >= lower_bound) & (station_data['daily_diff'] <= upper_bound)]
    
    # Compute variance of the filtered daily differences.
    variance = np.var(filtered_data['daily_diff'])
    print(f"Daily Variance for station (Unit) {chosen_unit} (after outlier removal): {variance:.2f}")
    
    # Plot the daily net entrance change.
    plt.figure(figsize=(14, 7))
    plt.plot(filtered_data['day'], filtered_data['daily_diff'], marker='o', linestyle='-')
    plt.title(f'Daily Net Entrance Change for Station (Unit) {chosen_unit}')
    plt.xlabel('Date')
    plt.ylabel('Daily Net Entrance Change')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.text(0.05, 0.95, f'Variance: {variance:.2f}', transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.show()
    print("Station-level daily visualization complete.")

# ----------------- New Functions for Timestamp-Level Differences -----------------

def compute_timestamp_station_entries(df):
    """
    For each station (identified by 'Unit') and each timestamp (DATETIME),
    aggregate the cumulative 'Entries' by summing across all turnstiles for that station.
    Then, for each station, compute the net change between consecutive aggregated timestamps.
    """
    print("Computing station entries at each timestamp...")
    # Group by Unit and DATETIME, summing up the cumulative 'Entries'
    ts_station = df.groupby(['Unit', 'DATETIME'], as_index=False)['Entries'].sum()
    
    # For each station, compute the difference between consecutive timestamps
    ts_station.sort_values(by=['Unit', 'DATETIME'], inplace=True)
    ts_station['timestamp_diff'] = ts_station.groupby('Unit')['Entries'].diff().fillna(0)
    
    print("Timestamp station entries computed. Sample:")
    print(ts_station.head())
    return ts_station

def visualize_station_timestamp_diff(ts_station):
    """
    Randomly choose one station (by 'Unit') and plot its net entrance change for each timestamp,
    after removing far outliers using the IQR method.
    """
    print("Starting timestamp-level visualization...")
    # Randomly choose one station (by 'Unit')
    units = ts_station['Unit'].unique()
    chosen_unit = random.choice(units)
    print(f"Chosen station (Unit): {chosen_unit}")
    
    station_data = ts_station[ts_station['Unit'] == chosen_unit].copy()
    station_data.sort_values(by='DATETIME', inplace=True)
    
    # Remove outliers from the timestamp differences using the IQR method.
    Q1 = station_data['timestamp_diff'].quantile(0.25)
    Q3 = station_data['timestamp_diff'].quantile(0.75)
    IQR = Q3 - Q1
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    filtered_data = station_data[(station_data['timestamp_diff'] >= lower_bound) & (station_data['timestamp_diff'] <= upper_bound)]
    
    # Compute variance of the filtered differences.
    variance = np.var(filtered_data['timestamp_diff'])
    print(f"Timestamp Variance for station (Unit) {chosen_unit} (after outlier removal): {variance:.2f}")
    
    # Plot the differences over time.
    plt.figure(figsize=(14, 7))
    plt.plot(filtered_data['DATETIME'], filtered_data['timestamp_diff'], marker='o', linestyle='-')
    plt.title(f'Timestamp-level Net Entrance Change for Station (Unit) {chosen_unit}')
    plt.xlabel('Timestamp')
    plt.ylabel('Net Entrance Change')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.text(0.05, 0.95, f'Variance: {variance:.2f}', transform=plt.gca().transAxes,
             fontsize=12, verticalalignment='top', bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))
    plt.show()
    print("Timestamp-level visualization complete.")

if __name__ == '__main__':
    print("Project started.")
    
    # Load data
    df = load_data(FILE_PATH)
    
    # Preprocess data
    df = preprocess_data(df)
    
    # Compute daily station entries (aggregated over all turnstiles in each station)
    # station_daily = compute_daily_station_entries(df)
    # Visualize the daily net entrance change for one random station
    # visualize_station_daily_diff(station_daily)
    
    # --- New Timestamp-Level Analysis ---
    ts_station = compute_timestamp_station_entries(df)
    visualize_station_timestamp_diff(ts_station)
    
    print("Project completed successfully.")
