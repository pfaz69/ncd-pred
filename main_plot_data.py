from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from data_setup import _dataset_path
time_series_target = [
    'Acc. Substation Trafo #131',
    'Acc. Substation Trafo #133',
    'Acc. Substation Trafo #135',
    'Acc. Substation Trafo #232'
]
labels = ['$P_1$', '$P_2$', '$P_3$', '$P_4$']
ds_folder_name = 'fincantieri'
ds_file_name = 'TimeSeries-HV_Distribution-SHARED_Data_Only.csv'
chosen_index = 'Time-stamp'
ds_file = _dataset_path(ds_folder_name, ds_file_name)
df = pd.read_csv(ds_file)
df[chosen_index] = pd.to_datetime(df[chosen_index])
df = df.set_index(chosen_index)
df = df[time_series_target]

# Filling gaps in the data
df = df.interpolate(method='linear')  # Linear interpolation
df = df.fillna(method='bfill')  # Backward fill
df = df.fillna(method='ffill')  # Forward fill
data = np.array(df.values.T)

# Normalizing data between 0 and 1
data_normalized = (data - np.min(data, axis=1, keepdims=True)) / (np.max(data, axis=1, keepdims=True) - np.min(data, axis=1, keepdims=True))

# Create figure 1 (original separate plots)
fig1, axes = plt.subplots(nrows=data_normalized.shape[0], ncols=1, figsize=(10, 2 * data_normalized.shape[0]), sharex=True)
lim = 100
for i, ax in enumerate(axes):
    ax.plot(df.index[-lim:], data_normalized[i][-lim:])
    ax.set_yticks(np.linspace(0, 1, 5))  # Adding y-ticks
    ax.set_ylabel(labels[i], rotation=0, labelpad=20, fontsize=14)  # Making labels larger
plt.tight_layout()
plt.savefig("dataset_streams_separate")

# Create figure 2 (all plots on same axes)
fig2, ax = plt.subplots(figsize=(10, 6))
for i in range(data_normalized.shape[0]):
    ax.plot(df.index[-lim:], data_normalized[i][-lim:], label=labels[i])
ax.set_yticks(np.linspace(0.5, 1, 5))
ax.set_ylabel('Normalized Power', fontsize=14)
ax.legend()
plt.tight_layout()
plt.savefig("dataset_streams_combined")

# Show both figures
plt.show()