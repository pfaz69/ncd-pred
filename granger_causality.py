import numpy as np
from statsmodels.tsa.stattools import grangercausalitytests
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from scipy.signal import welch, csd




def plot_granger_matrix(matrix, title, graph, path):
    fig, ax = plt.subplots()
    ax.set_title(title+graph)
    ax.set_xlabel('Mode')
    ax.set_ylabel('Mode')
    ax.set_xticks(np.arange(len(matrix)))
    ax.set_yticks(np.arange(len(matrix)))
    ax.set_xticklabels(np.arange(1, len(matrix) + 1))
    ax.set_yticklabels(np.arange(1, len(matrix) + 1))
    
    for i in range(len(matrix)):
        for j in range(len(matrix[i])):
            if matrix[i][j] is not None:
                circle = plt.Circle((j, i), matrix[i][j], color='blue', fill=False)
                ax.add_artist(circle)
            else:
                ax.plot(j, i, 'rx')  # Cross out the cell

    ax.set_xlim(-0.5, len(matrix) - 0.5)
    ax.set_ylim(-0.5, len(matrix) - 0.5)
    ax.set_aspect('equal')
    ax.invert_yaxis() 
    ax.grid(True, which='both', color='black', alpha=0.2)  
    plt.savefig(f'{path}/{graph}')
    #plt.show()


def plot_stream_modes(data1, data2, title, filename, scale):
    plt.figure()
    plt.plot(data1[-len(data1)//scale:], label='Stream 1')
    plt.plot(data2[-len(data2)//scale:], label='Stream 2')
    plt.title(title)
    plt.legend()
    plt.savefig(filename)
    plt.close()



'''
def granger_causality_stream_modes(stream_modes_tr, maxlag=2):
    num_of_streams_in_the_dataset = len(stream_modes_tr)
    num_of_modes = len(stream_modes_tr[0])
    granger_matrix = np.zeros((num_of_modes, num_of_modes))

    for k in range(num_of_streams_in_the_dataset):
        for h in range(num_of_streams_in_the_dataset):
            for i in range(num_of_modes):
                for j in range(num_of_modes):
                    data = np.column_stack((stream_modes_tr[k][j], stream_modes_tr[h][i]))
                    result = grangercausalitytests(data, maxlag=maxlag, verbose=False)
                    for key in result:
                        granger_matrix[k][key-1] = result[key][0]['ssr_ftest'][1]

            plot_granger_matrix(granger_matrix, f'Granger causality for', f'stream_modes_tr_{k+1}_{h+1}')

'''



def granger_causality_stream_modes_2(stream_modes_tr, maxlag=2, save_graph_path='Granger_Results'):
    num_of_streams_in_the_dataset = len(stream_modes_tr)
    num_of_modes = len(stream_modes_tr[0])
    granger_matrix = np.zeros((num_of_modes, num_of_modes))

    for k in range(num_of_streams_in_the_dataset):
        for h in range(num_of_streams_in_the_dataset):
            save_path = f'{save_graph_path}/_{k+1}_{h+1}_'
            os.makedirs(save_path, exist_ok=True)
            for i in range(num_of_modes):
                for j in range(num_of_modes):
                    data = np.column_stack((stream_modes_tr[k][j], stream_modes_tr[h][i]))
                    
                    # Normalize the data
                    scaler = StandardScaler()
                    data_normalized = scaler.fit_transform(data)
                    
                    result = grangercausalitytests(data_normalized, maxlag=maxlag, verbose=False)
                    for key in result:
                        granger_matrix[k][key-1] = result[key][0]['ssr_ftest'][1]

                    # Plot and save the graphs with normalized data
                    plot_stream_modes(data_normalized[:, 0], 
                                      data_normalized[:, 1], 
                                      f'Stream Mode {j+1}-{i+1}', 
                                      f'{save_path}/stream_mode_{j+1}_{i+1}.png',
                                      max(i+1, j+1))

            plot_granger_matrix(granger_matrix, 
                                f'Granger causality for ', 
                                f'stream_modes_tr_{k+1}_{h+1}', save_graph_path)




def granger_causality_stream_modes(stream_modes_tr, maxlag=2, save_graph_path='Granger_Results'):
    num_of_streams_in_the_dataset = len(stream_modes_tr)
    num_of_modes = len(stream_modes_tr[0])
    granger_matrix = np.zeros((num_of_modes, num_of_modes))

    for k in range(num_of_streams_in_the_dataset):
        for h in range(num_of_streams_in_the_dataset):
            save_path = f'{save_graph_path}/_{k+1}_{h+1}_'
            os.makedirs(save_path, exist_ok=True)
            for i in range(num_of_modes):
                for j in range(num_of_modes):
                    data = np.column_stack((stream_modes_tr[k][j], stream_modes_tr[h][i]))
                    
                    # Normalize the data
                    scaler = StandardScaler()
                    data_normalized = scaler.fit_transform(data)
                    
                    result = grangercausalitytests(data_normalized, maxlag=maxlag, verbose=False)
                    for key in result:
                        granger_matrix[k][key-1] = result[key][0]['ssr_ftest'][1]

                    # Plot and save the graphs with normalized data
                    plot_stream_modes(data_normalized[:, 0], 
                                      data_normalized[:, 1], 
                                      f'Stream Mode {j+1}-{i+1}', 
                                      f'{save_path}/stream_mode_{j+1}_{i+1}.png',
                                      max(i+1, j+1))

            plot_granger_matrix(granger_matrix, 
                                f'Granger causality for ', 
                                f'stream_modes_tr_{k+1}_{h+1}', save_graph_path)


def compute_MSC(x, y, fs=1.0, nperseg=256):
    # Compute power spectral densities
    f, Pxx = welch(x, fs=fs, nperseg=nperseg)
    _, Pyy = welch(y, fs=fs, nperseg=nperseg)
    
    # Compute cross power spectral density
    _, Pxy = csd(x, y, fs=fs, nperseg=nperseg)

    # Paolo test: the following should returns 
    # a value (Pyx) that should be complex cogjugate of Pxy
    # Hence their modulus should be the same
    # apart from numerical errors <- this has been tested and it is confirmed
    #_, Pyx = csd(y, x, fs=fs, nperseg=nperseg)
    
    # Compute The MSC 
    C_xy = np.abs(Pxy)**2 / (Pxx * Pyy)
    
    return f, abs(C_xy)
