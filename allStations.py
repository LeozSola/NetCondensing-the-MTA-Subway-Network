import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import networkx as nx
from datetime import datetime
from tqdm import tqdm

# File path to your downloaded MTA turnstile CSV (update with your file path)
FILE_PATH = 'Data/MTA_Subway_Turnstile_Usage_Data__2022.csv'

def load_data(filepath):
    """Load the CSV file into a DataFrame."""
    print(f"Loading data from: {filepath}")
    df = pd.read_csv(filepath)
    print("Data loaded. Shape:", df.shape)
    return df

def preprocess_data(df):
    """Perform initial preprocessing of the dataset."""
    print("Starting preprocessing...")

    # Convert 'Date' and 'Time' columns into a single datetime column
    print("Converting Date and Time columns into DATETIME...")
    df['DATETIME'] = pd.to_datetime(df['Date'] + ' ' + df['Time'])
    
    # Sort the data by turnstile unit and datetime
    print("Sorting data by Unit and DATETIME...")
    df.sort_values(by=['Unit', 'DATETIME'], inplace=True)
    
    # Compute differences in cumulative counts for entries using transform (vectorized)
    print("Calculating difference in Entries for each Unit...")
    df['ENTRIES_DIFF'] = df.groupby('Unit')['Entries'].transform(lambda x: x.diff().fillna(0))
    
    # Filter out any negative differences (if any, due to counter resets)
    print("Filtering out negative differences...")
    df = df[df['ENTRIES_DIFF'] >= 0]
    
    print("Preprocessing complete. Sample data:")
    print(df.head())
    return df

def visualize_data(df):
    """Create a plot of hourly aggregated entries across all units."""
    print("Starting visualization...")
    
    # Set DATETIME as the index if not already set
    df.set_index('DATETIME', inplace=True)
    
    # Resample the data by hour and sum the entries differences across all records
    hourly_aggregated = df['ENTRIES_DIFF'].resample('H').sum()
    
    plt.figure(figsize=(12, 6))
    plt.plot(hourly_aggregated.index, hourly_aggregated.values, marker='o', linestyle='-')
    plt.title('Hourly Aggregated Entries Across All Units')
    plt.xlabel('Datetime')
    plt.ylabel('Total Entries Difference')
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.show()
    print("Visualization complete.")

if __name__ == '__main__':
    print("Project started.")
    # Load data
    df = load_data(FILE_PATH)
    
    # Preprocess data
    df = preprocess_data(df)
    
    # Visualize data
    visualize_data(df)
    
    print("Project completed successfully.")
