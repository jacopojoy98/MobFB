import pandas as pd
data = pd.read_csv('GaGASAN-main/data/FS_TKY/train.csv', names=['use_ID', 'loc_ID', 'latitude', 'longitude', 'time'], sep=',', header=0)
print(len(data))