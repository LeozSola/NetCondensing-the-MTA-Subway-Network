import pandas as pd
import numpy as np
from datetime import datetime
from tqdm import tqdm

# File paths
INPUT_FILE = 'Data/MTA_Subway_Turnstile_Usage_Data__2022.csv'
OUTPUT_FILE = 'Data/aggregated_station_data.csv'

def load_data(filepath):
    """Load the CSV file into a DataFrame and strip extra whitespace from headers."""
    print(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    # Remove extra whitespace from column headers
    df.columns = df.columns.str.strip()
    print(f"Data loaded. Shape: {df.shape}")
    print("Columns found:", df.columns.tolist())
    return df

def preprocess_data(df):
    """
    Preprocess the dataset:
      - Combine 'Date' and 'Time' into a single DATETIME column.
      - Sort by 'Unit' and DATETIME.
    """
    print("Starting preprocessing...")
    df['DATETIME'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    df.sort_values(by=['Unit', 'DATETIME'], inplace=True)
    print("Preprocessing complete. Sample data:")
    print(df.head())
    return df

def aggregate_station_data(df, output_file):
    """
    Aggregate the dataset at the station level.
    For each unique combination of station (identified by 'Unit') and timestamp (DATETIME),
    sum the numeric attributes ('Entries' and 'Exits') across all turnstiles.
    """
    print("Starting station-level aggregation...")
    aggregated_df = df.groupby(['Unit', 'DATETIME'], as_index=False)[['Entries', 'Exits']].sum()
    print("Aggregation complete. Sample of aggregated data:")
    print(aggregated_df.head())
    
    aggregated_df.to_csv(output_file, index=False)
    print(f"Aggregated station data saved to: {output_file}")
    return aggregated_df

def add_non_decreasing_flag(aggregated_df):
    """
    Add a new boolean column 'non_decreasing' for each station.
    For each station (grouped by 'Unit'), the flag is True if the current row's 'Entries'
    is greater than or equal to the previous row's value, and False otherwise.
    For the first timestamp in each group, the flag is set to True.
    """
    print("Adding non-decreasing flag column...")
    aggregated_df['non_decreasing'] = aggregated_df.groupby('Unit')['Entries'].transform(
        lambda x: (x >= x.shift(1)).fillna(True)
    )
    print("Flag column added. Sample:")
    print(aggregated_df.head())
    return aggregated_df

if __name__ == '__main__':
    print("Script started.")
    
    # Load and preprocess the data
    df_full = load_data(INPUT_FILE)
    df_processed = preprocess_data(df_full)
    
    # Aggregate the data at the station level (one row per station per timestamp)
    aggregated_station_df = aggregate_station_data(df_processed, OUTPUT_FILE)
    
    # Add the non_decreasing flag (current row compared with previous row)
    aggregated_station_df = add_non_decreasing_flag(aggregated_station_df)
    
    # Save the final aggregated dataset to the same OUTPUT_FILE (without "with flag" in the filename)
    aggregated_station_df.to_csv(OUTPUT_FILE, index=False)
    print(f"Final aggregated dataset saved to: {OUTPUT_FILE}")
    
    print("Script completed successfully.")
