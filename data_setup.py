import os
from pathlib import Path

import pandas as pd
import numpy as np


def _data_root() -> Path:
    """Root directory for datasets (override with NCD_PRED_DATA_DIR)."""
    override = os.environ.get("NCD_PRED_DATA_DIR")
    if override:
        return Path(override)
    return Path(__file__).resolve().parent / "data"


def _dataset_path(folder: str, filename: str) -> Path:
    """Resolve a CSV/file under data/; folder may contain subdirectories."""
    return _data_root() / folder / filename


def _fill_missing(values):
    one_day = 60 * 24
    for row in range(values.shape[0]):
        for col in range(values.shape[1]):
            if np.isnan(values[row, col]):
                values[row, col] = values[row - one_day, col]



def load_data(name, time_series_target):

    if name == "fincantieri":
        ds_folder_name = 'fincantieri'
        ds_file_name = 'TimeSeries-HV_Distribution-SHARED_Data_Only.csv'
        chosen_index = 'Time-stamp'
        ds_file = _dataset_path(ds_folder_name, ds_file_name)
        df = pd.read_csv(ds_file)
        df[chosen_index] = pd.to_datetime(df[chosen_index]) 
        df = df.set_index(chosen_index)
        df_input = df[time_series_target]
    elif name == "IHEPC":
        ds_folder_name = 'IHEPC'
        ds_file_name = 'household_power_consumption.txt'
        chosen_index = 'Date_Time'
        ds_file = _dataset_path(ds_folder_name, ds_file_name)
        df = pd.read_csv(ds_file, sep=';', na_values=['?'], infer_datetime_format=True, parse_dates=[[0, 1]])
        df[chosen_index] = pd.to_datetime(df[chosen_index])        
        df = df.set_index(chosen_index)
        _fill_missing(df.values)
        df_input = df[time_series_target]
    elif name == "Test_1D":
        # univariate data  
        T = 1000 
        t = np.linspace(1/T, 1, T)
        f_1 = 2  
        f_2 = 24  
        f_3 = 288        
        v_1 = (np.cos(2*np.pi*f_1*t))  
        v_2 = 1/4*(np.cos(2*np.pi*f_2*t))  
        v_3 = 1/16*(np.cos(2*np.pi*f_3*t))  

        f = v_1 + v_2 + v_3 + 0.1*np.random.randn(v_1.size)  

        df_input = pd.DataFrame(f)
    elif name == "IOWA":
        ds_folder_name = 'Ship_modes/5415M CFD time histories'
        ds_file_name = '5415M-CFD-time-histories-Iowa-INM.txt'
        chosen_index = 'Time-stamp'
        ds_file = _dataset_path(ds_folder_name, ds_file_name)
        df = pd.read_csv(ds_file, delim_whitespace=True)
        #df_input = df.iloc[:, time_series_target[0]]
        df_input = df.iloc[:, time_series_target]
    elif name == "Solar_Radiation_Siracusa":
        ds_folder_name = 'Solar_Radiation_Siracusa'
        ds_file_name = 'Siracusa_37.067_15.275_SA3_0deg_0deg_2005_2023_data_only.csv'
        chosen_index = 'time'
        ds_file = _dataset_path(ds_folder_name, ds_file_name)
        df = pd.read_csv(ds_file)
        #df_input = df.iloc[:, time_series_target[0]]
        df_input = df.iloc[:, time_series_target]
    elif name == "Solar_Radiation_Torino":
        ds_folder_name = 'Solar_Radiation_Torino'
        #ds_file_name = 'Torino_45.061_7.661_SA3_0deg_0deg_2005_2005_data_only.csv'
        ds_file_name = 'Torino_45.064_7.672_SA3_0deg_0deg_2005_2023_data_only.csv'
        #ds_file_name = 'Torino_45.068_7.632_E5_0deg_0deg_2021_2023_data_only.csv'
        chosen_index = 'time'
        ds_file = _dataset_path(ds_folder_name, ds_file_name)
        df = pd.read_csv(ds_file)
        #df_input = df.iloc[:, time_series_target[0]]
        df_input = df.iloc[:, time_series_target]
    elif name == "Solar_Radiation_Reykjavik":
        ds_folder_name = 'Solar_Radiation_Reykjavik'
        ds_file_name = 'Reykjavik_64.119_-21.926_E5_0deg_0deg_2021_2023_data_only.csv'
        chosen_index = 'time'
        ds_file = _dataset_path(ds_folder_name, ds_file_name)
        df = pd.read_csv(ds_file)
        #df_input = df.iloc[:, time_series_target[0]]
        df_input = df.iloc[:, time_series_target]
    elif name == "Artificial2D_1":
        t = np.arange(1, 1000+1) / 1000
        f_channel1 = (np.cos(2*np.pi*2*t)) + (1/16*(np.cos(2*np.pi*36*t))) + 1/8*(np.cos(2*np.pi*64*t))# Channel 1 contains 2 Hz and 36Hz tones
        f_channel2 = (1/4*(np.cos(2*np.pi*24*t))) + (1/16*(np.cos(2*np.pi*44*t))) + 1/12*(np.cos(2*np.pi*88*t))# Channel 2 contains 24 Hz and 44Hz tones
        dataset = np.array([f_channel1, f_channel2]).T
        df_input = pd.DataFrame(dataset)

    return df_input



def create_sequences(data, time_steps, forecasting_steps, increment):
    X, y = [], []

    for i in range(0, len(data) - time_steps - forecasting_steps + 1, increment):
        # Extract input sequence (X)
        input_sequence = data[i:i + time_steps, :]

        # Extract target sequence (y)
        target_sequence = data[i + time_steps:i + time_steps + forecasting_steps, :]

        X.append(input_sequence)
        y.append(target_sequence)

    return np.array(X), np.array(y)

def create_sequences_nd(data, time_steps, forecasting_steps, increment):
    X, y = [], []

    for i in range(0, data.shape[-1] - time_steps - forecasting_steps + 1, increment):
        # Extract input sequence (X)
        input_sequence = data[..., i:i + time_steps]

        # Extract target sequence (y)
        target_sequence = data[..., i + time_steps:i + time_steps + forecasting_steps]

        X.append(input_sequence)
        y.append(target_sequence)

    return np.array(X), np.array(y)


def split_data(data, split):
    train = data[:-split]
    test = data[-split:]
    return train, test


def split_data_multitest(data, num_tests, step_test):
    train = data[:-step_test*num_tests]
    tests = []
    for i in range(num_tests):
        start = -step_test*(num_tests - i)
        stop = -step_test*(num_tests - i - 1)
        stop = None if stop == 0 else stop
        tests.append(data[start:stop])
    return train, tests

def split_data_multitest_nd(data, num_tests, step_test):
    train = data[..., :-step_test*num_tests]
    tests = []
    for i in range(num_tests):
        start = -step_test*(num_tests - i)
        stop = -step_test*(num_tests - i - 1)
        stop = None if stop == 0 else stop
        tests.append(data[..., start:stop])
    return train, tests


