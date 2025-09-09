import pandas as pd
import pikle
import numpy
import os
import skmob

def trips_from_gps(df):
    tdf = skmob.TrajDataFrame(df, timestamp=True, user_id=True)
    trips = skmob.TrajDataFrame.to_trips(tdf, min_trip_duration=5, max_trip_duration=1440, min_trip_distance=0.1)
    return trips.to_csv(index=False)

def gps_from_gps(df):
    tdf = skmob.TrajDataFrame(df, timestamp=True, user_id=True)
    return tdf.to_csv(index=False)

def trips_from_trips(file_path):   


for name in os.path.listdir('Processed_data'):
    if os.path.exists('Data/name/gps.csv'):
        df = pd.read_csv('Data/name/gps.csv')
        trips_data = trips_from_gps(df)
        with open('Processed_data/name/trips.txt', 'w') as f:
            f.write(trips_data)
        gps_data = gps_from_gps(df)
        with open('Processed_data/name/gps.txt', 'w') as f:
            f.write(gps_data)

    elif os.path.exsists('Data/name/trips.txt'):
        trips_data = trips_from_trips('Data/name/trips.txt')
        with open('Processed_data/name/trips.txt', 'w') as f:
            f.write(trips_data)

    




