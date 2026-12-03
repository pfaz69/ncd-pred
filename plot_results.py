import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import root_mean_squared_error
from sklearn.preprocessing import MinMaxScaler
from scipy.stats import norm
import matplotlib.patches as patches
from itertools import combinations
from scipy.optimize import curve_fit

'''
def plot_graphs(do_scale_data_0_1, scaler, num_tests, models, target_graph, ensemble, label_ensemble, file_out, halos, do_show = False):
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
    line_styles = ['-', '--', '-.', ':']
    plt.figure(figsize=(12, 9))
    for j in range(num_tests):
        for i, model in enumerate(models):
            # Plot the forecast for the original signal
            pd = model.predict_direct[j].copy()
            pr = model.predict_recursive[j].copy()
            if do_scale_data_0_1:
                pd = scaler.fit_transform(pd)
                pr = scaler.fit_transform(pr)

            plt.plot(pd, color=colors[i % len(colors)], linestyle=line_styles[i % len(line_styles)], label=model.labels[0])
            plt.plot(pr, color=colors[(i + len(models)) % len(colors)], linestyle=line_styles[(i + len(models)) % len(line_styles)], label=model.labels[1])
            if halos[i] is not None:
                plt.fill_between(np.arange(len(pr)), 
                                np.squeeze(pr - halos[i]), 
                                np.squeeze(pr + halos[i]), 
                                color=colors[i % len(colors)], alpha=0.2)

        tg = target_graph[j].copy()
        en = ensemble[j].copy()
        if do_scale_data_0_1:
            tg = scaler.fit_transform(tg)
            en = scaler.fit_transform(en)

        plt.plot(tg, color='k', linestyle='-', label='target')
        plt.plot(en, color='c', linestyle='-', label=label_ensemble)



        plt.legend()
        plt.savefig(f"{file_out}_test_{j+1}", dpi=500)
        if do_show:
            plt.show()
        plt.close()
'''


def plot_graphs(do_scale_data_0_1, num_tests, models, target_graph, ensemble, label_ensemble, file_out, halos, do_show=False):
    
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
    line_styles = ['-', '--', '-.', ':']
    font_size = 16
    plt.figure(figsize=(12, 9))
    
    for j in range(num_tests):
        # Create a new scaler for each test
        scaler = MinMaxScaler()
        # Fit the scaler to the target graph
        if do_scale_data_0_1:
            scaler.fit(target_graph[j])  # target_graph[j] is (N, 1)

        for i, model in enumerate(models):
            # Plot the forecast for the original signal
            pd = model.predict_direct[j].copy()  # Shape (N, M)
            pr = model.predict_recursive[j].copy()  # Shape (N, M)
            
            if do_scale_data_0_1:
                # Scale each feature (column) of pd and pr independently
                for k in range(pd.shape[1]):
                    pd[:, k] = scaler.transform(pd[:, k].reshape(-1, 1)).flatten()
                    pr[:, k] = scaler.transform(pr[:, k].reshape(-1, 1)).flatten()

            # Aggregate plots for each column
            for k in range(pd.shape[1]):
                plt.plot(pd[:, k], color=colors[i % len(colors)], linestyle=line_styles[i % len(line_styles)], label=f"{model.labels[0]} (col {k+1})")
                plt.plot(pr[:, k], color=colors[(i + len(models)) % len(colors)], linestyle=line_styles[(i + len(models)) % len(line_styles)], label=f"{model.labels[1]} (col {k+1})")
            
            if halos[i] is not None:
                for k in range(pr.shape[1]):
                    plt.fill_between(
                        np.arange(len(pr[:, k])),
                        np.squeeze(pr[:, k] - halos[i][:, k]),
                        np.squeeze(pr[:, k] + halos[i][:, k]),
                        color=colors[i % len(colors)],
                        alpha=0.2
                    )

        tg = target_graph[j].copy()  # Shape (N, 1)
        if do_scale_data_0_1:
            tg = scaler.transform(tg)
        plt.plot(tg, color='k', linestyle='-', label='target')

        if len(models) > 1:
            en = ensemble[j].copy()  # Assuming ensemble has shape (N, 1)
            if do_scale_data_0_1:
                en = scaler.transform(en)
            plt.plot(en, color='c', linestyle='-', label=label_ensemble)

        plt.xticks(fontsize=font_size)
        plt.yticks(fontsize=font_size)

        # plt.legend()
        plt.savefig(f"{file_out}_test_{j+1}.png", dpi=500)
        if do_show:
            plt.show()
        plt.close()


def plot_losses(models, file_out, do_show = False):
    plt.figure(figsize=(10, 6))

    for model in models:
        if model.loss_history.history['loss'] is not None:
            plt.plot(model.loss_history.history['loss'], label=model.labels[0])

    plt.title('Model loss')
    plt.ylabel('Loss')
    plt.xlabel('Epoch')
    plt.legend(loc='upper right')
    plt.savefig(file_out)
    if do_show:
        plt.show()
    plt.close()


def plot_RMSEs(num_tests, models, target_graph, ensemble, file_out, do_show = False):
    labels = []
    rmse_values = []
    for j in range(num_tests):
    
        for model in models:
            if len(model.predict_direct[j]) > 0:
                labels.append(model.labels[0])
                rmse_values.append(root_mean_squared_error(target_graph[j], model.predict_direct[j][:, 0]))
            
            labels.append(model.labels[1])
            rmse_values.append(root_mean_squared_error(target_graph[j], model.predict_recursive[j][:, 0]))
        
        labels += ['ensemble']
        rmse_values += [root_mean_squared_error(target_graph[j], ensemble[j][:, 0])]
        
        x = np.arange(len(labels))
        width = 0.6

        fig, ax = plt.subplots()
        #rects = ax.bar(x, rmse_values, width, color = ['b', 'g']*int(len(labels)*0.5 - 1) + ['r', 'c'])
        rects = ax.bar(x, rmse_values, width, color = ['b', 'g']*(len(labels)//2) + ['c'])

        ax.set_ylabel('RMSE')
        ax.set_title('RMSEs of Models')
        ax.set_xticks(x)
        ax.set_xticklabels(labels)

        for rect in rects:
            height = rect.get_height()
            ax.text(rect.get_x() + rect.get_width()/2., 0.5*height,
                    '%.2f' % float(height),
                    ha='center', va='bottom', color='yellow')

        fig.tight_layout()
        fig.set_size_inches(15, 9)
        plt.savefig(f"{file_out}_test_{j+1}", dpi=500)
        if do_show:
            plt.show()
        plt.close()



def plot_seasonality(result, do_show = False):
    result.plot()
    if do_show:
        plt.show()
    plt.close()


def plot_vstack_original_reconstructed(data1, data2, labels, do_show = False):
    nrows, ncols = 2, data1.shape[0]
    fig, ax = plt.subplots(nrows, ncols)
    # Reshape ax if ncols is 1
    if ncols == 1:
        ax = ax[:, np.newaxis]
    for r in range(nrows):
        for c in range(ncols):
            graph = data1[c] if r == 0 else np.sum(data2[:, :, c].real, axis=0)
            ax[r][c].set_title(labels[r])
            ax[r][c].plot(graph)
    if do_show:
        plt.show()
    plt.close()

def plot_combined(do_scale_data_0_1, data1, data2, labels, tau, file_out, do_show=False):
    d1 = np.copy(data1[0])
    d2 = np.copy(np.sum(data2[:, :, 0].real, axis=0))
    if do_scale_data_0_1:
        d1 = d1/np.max(data1[0])
        d2 = d2/np.max(data1[0])
    plt.figure(figsize=(12,6))
    plt.plot(d1, label=labels[0])
    plt.plot(d2, label=labels[1])
    plt.title(f"tau = {tau}")
    plt.legend()

    plt.savefig(file_out)
    if do_show:
        plt.show()

    plt.close()

def plot_graph_list(data, labels, reference, file_out, do_show=False):
    if not (0 <= reference < len(data)):
        raise ValueError("Invalid reference index. Must be between 0 and len(data) - 1.")

    fig, ax = plt.subplots()

    for (d, label) in zip(data, labels):
        if label == 'ref':
            ax.plot(d, label=label, color="black", linewidth=2)
        else:
            ax.plot(d, label=label)

    ax.legend()

    ax.set_title("VMD Graphs")
    ax.set_xlabel("X-axis")
    ax.set_ylabel("Y-axis")

    # Optionally display the plot
    if do_show:
        plt.show()

    plt.savefig(file_out, dpi=500, bbox_inches="tight")
    plt.close()

'''
def plot_2_graphs(i_test, graphs, labels, dir_plot, model_type, do_scale_data_0_1, type_graph, do_show = False):

    scaler = MinMaxScaler()

    # Plot the forecast for the original signal
    fc = graphs[0].copy()
    ts = graphs[1].copy()
    if do_scale_data_0_1:
        fc = scaler.fit_transform(fc)
        ts = scaler.transform(ts)
    plt.figure(figsize=(12,6))
    plt.plot(fc, label=labels[0])
    plt.plot(ts, label=labels[1])
    plt.legend()
    plt.savefig(f"{dir_plot}/{model_type}_vmd_{type_graph}_{i_test}", dpi=500)

    if do_show:
        plt.show()
    plt.close()
'''

def plot_N_graphs(i_test, graphs, labels, dir_plot, model_type, do_scale_data_0_1, type_graph, val_extra_normalization_for_latex = None, do_show = False):

    # This is temporary to highight our results
    line_styles = ['dashed', 'dotted', 'dashdot', ':', 'dashed', 'solid']
    #line_thick = [1, 1, 1, 1, 3, 3]
    line_thick = [1, 1, 3, 3]
    font_size = 20
    scaler = MinMaxScaler()

    plt.figure(figsize=(12,6))
    '''
    for i in range(len(graphs)):
        data = graphs[i].copy()
        if do_scale_data_0_1:
            data = scaler.fit_transform(data)
        plt.plot(data, label=labels[i])
    '''

    # Fit the scaler on the last dataset (observation)
    if val_extra_normalization_for_latex is not None:
        do_scale_data_0_1 = False # val_extra_normalization_for_latex wins over do_scale_data_0_1
    if do_scale_data_0_1:
        scaler.fit(graphs[-1])

    for i in range(len(graphs)):
        data = graphs[i].copy()
        if do_scale_data_0_1:
            data = scaler.transform(data)
        elif val_extra_normalization_for_latex is not None:
            data = data.squeeze()/val_extra_normalization_for_latex
        plt.plot(data, label=labels[i], linestyle=line_styles[i%len(graphs)], linewidth=line_thick[i%len(graphs)])


    plt.legend(prop={'size': font_size - 3})
    plt.xlabel("Time Steps", fontsize=font_size)
    if val_extra_normalization_for_latex is not None or do_scale_data_0_1 is True:
        plt.ylabel("Normalized Power", fontsize=font_size) 
    else:
        plt.ylabel("Power", fontsize=font_size) 
    plt.xticks(fontsize=font_size - 3)
    plt.yticks(fontsize=font_size - 3)
    if dir_plot is not None:
        plt.savefig(f"{dir_plot}/{model_type}_vmd_{type_graph}_{i_test}", dpi=500)

    if do_show:
        plt.show()
    plt.close()





def plot_N_graphs_b(i_test, graphs, labels, dir_plot, model_type, do_scale_data_0_1, styles=None, colors=None, do_show = False):
    scaler = MinMaxScaler()

    plt.figure(figsize=(12,6))
    for i in range(len(graphs)):
        data = graphs[i].copy()
        if do_scale_data_0_1:
            data = scaler.fit_transform(data)
        style = '-' if styles is None else styles[i]
        color = None if colors is None else colors[i]
        plt.plot(data, label=labels[i], linestyle=style, color=color)

    plt.legend(prop={'size': 14})
    plt.xticks(fontsize=14)
    plt.yticks(fontsize=14)
    plt.savefig(f"{dir_plot}/{model_type}_vmd_vs_whole_{i_test}", dpi=500)

    if do_show:
        plt.show()
    plt.close()


def plot_2_RMSEs(i_test, model_whole, forecast_signal, testY, dirs_plot, type_graph, do_show = False):

    # SRMSE
    rmse_testPredict_f = root_mean_squared_error(testY, model_whole)

    # Compute RMSE for forecast_signal
    rmse_forecast_signal = root_mean_squared_error(testY, forecast_signal)

    print("RMSE w/o VMD: ", rmse_testPredict_f)
    print("RMSE w VMD: ", rmse_forecast_signal)
    # Write RMSE values to a text file
    with open(f"{dirs_plot[1]}/rmse_results_{type_graph}_{i_test}.txt", 'w') as f:
        f.write(f"RMSE w/o VMD: {rmse_testPredict_f}\n")
        f.write(f"RMSE w VMD: {rmse_forecast_signal}\n")


    # Plot RMSE values
    plt.figure(figsize=(12,6))
    plt.bar(['RMSE w/o VMD', 'RMSE + VMD'], [rmse_testPredict_f, rmse_forecast_signal])
    plt.ylabel('RMSE')
    plt.title('RMSE of Predictions')
    plt.savefig(f"{dirs_plot[1]}/compare_{type_graph}_{i_test}")

    if do_show:
        plt.show()
    plt.close()


def plot_dots(data, do_show = False):
    colors = ['blue', 'red', 'green', 'purple']
    # Plot the data points as black circles
    for i, vec in enumerate(data.T):
        plt.scatter(vec, [0]*len(vec), color=colors[i % len(colors)])
    if do_show:
        plt.show()


def plot_gmm(data, centers, best_gmm, do_show = False):

    

    # Plot the centers of each Gaussian as green dots
    plt.scatter(centers, [0]*len(centers), color='black')

    # Plot the Gaussians
    x = np.linspace(min(data.reshape(-1, 1)), max(data.reshape(-1, 1)), 1000).reshape(-1, 1)
    for mean, covar, weight in zip(best_gmm.means_, best_gmm.covariances_, best_gmm.weights_):
        plt.plot(x, weight*norm.pdf(x, mean, np.sqrt(covar)), color='grey')

    if do_show:
        plt.show()


def plot_cumulative_RMSEs(signals, target, labels, file, threshold = None, cap_func = None, do_graph=False, do_show=False):
    """
    Compute RMSE, MAE, SMAPE, MASE, and RMSSE for multiple signals, and optionally plot RMSE.
    """

    if threshold is None:
        # Calculate RMSE for each signal
        rmse_values = [np.sqrt(np.mean((signal - target) ** 2)) for signal in signals]

        # Calculate MAE for each signal
        mae_values = [np.mean(np.abs(signal - target)) for signal in signals]

        # Calculate SMAPE for each signal
        smape_values = [100 * np.mean(np.abs(signal - target) / ((np.abs(signal) + np.abs(target)) / 2)) for signal in signals]

        # Calculate denominator for MASE and RMSSE (naive forecast based on persistence/random walk)
    else:
        # Compute RMSE while ignoring elements where target[i, 0] < threshold
        rmse_values = [
            np.sqrt(np.mean((signal[target[:, 0] >= threshold] - target[target[:, 0] >= threshold]) ** 2))
            for signal in signals
        ]

        # Compute MAE while ignoring elements where target[i, 0] < threshold
        mae_values = [
            np.mean(np.abs(signal[target[:, 0] >= threshold] - target[target[:, 0] >= threshold]))
            for signal in signals
        ]

        # Compute SMAPE while ignoring elements where target[i, 0] < threshold
        smape_values = [
            100 * np.mean(
                np.abs(signal[target[:, 0] >= threshold] - target[target[:, 0] >= threshold])
                / ((np.abs(signal[target[:, 0] >= threshold]) + np.abs(target[target[:, 0] >= threshold])) / 2)
            )
            for signal in signals
        ]

        # # Compute RMSE while applying np.minimum for capping
        # rmse_values = [
        #     np.sqrt(np.mean((np.minimum(signal, cap_func + threshold) - target) ** 2))
        #     for signal in signals
        # ]

        # # Compute MAE while applying np.minimum for capping
        # mae_values = [
        #     np.mean(np.abs(np.minimum(signal, cap_func + threshold) - target))
        #     for signal in signals
        # ]

        # # Compute SMAPE while applying np.minimum for capping
        # smape_values = [
        #     100 * np.mean(
        #         np.abs(np.minimum(signal, cap_func + threshold) - target)
        #         / ((np.abs(np.minimum(signal, cap_func + threshold)) + np.abs(target)) / 2)
        #     )
        #     for signal in signals
        # ]


    naive_forecast = np.roll(target, 1)  # Shift target signal by 1 (random walk)
    
    naive_error = np.abs(target[1:] - naive_forecast[1:])  # Errors for naive forecast
    mase_denominator = np.mean(naive_error)  # Mean Absolute Error (MAE) of naive forecast
    rmsse_denominator = np.sqrt(np.mean(naive_error ** 2))  # Root Mean Squared Error (RMSE) of naive forecast

    # Calculate MASE and RMSSE for each signal
    mase_values = [np.mean(np.abs(signal[1:] - target[1:]) / mase_denominator) for signal in signals]
    rmsse_values = [np.sqrt(np.mean((signal[1:] - target[1:]) ** 2)) / rmsse_denominator for signal in signals]

    if do_graph:
        # Create a bar plot for RMSE
        plt.figure(figsize=(10, 6))
        if labels is not None:
            plt.bar(labels, rmse_values, color='blue', alpha=0.7)
        #plt.xlabel('Signals')
        plt.xticks(fontsize=16)
        #plt.ylabel('RMSE')
        #plt.title('RMSE of Signals vs Target')
        plt.grid(True)

        # Save the plot to the specified file
        if file is not None:
            plt.savefig(file)
        if do_show:
            plt.show()
        plt.close()

    return rmse_values, mae_values, smape_values, mase_values, rmsse_values

def plot_granger(len_data, granger_dict_lst):
    num_plots = len_data * (len_data + 1) // 2 - 4  # -4 Removes the self-causality
    _, axes = plt.subplots(num_plots, 1, figsize=(10, 2 * num_plots))

    plot_index = 0
    for i in range(len_data):
        for j in range(i, len_data):
            if j > i:  # If i == j the corresponding coefficient is trivially 1 for all the freqs
                ax = axes[plot_index]
                granger_dict = granger_dict_lst[i*len_data+j]
                frequencies = list(granger_dict.keys())
                coefficients = list(granger_dict.values())
                ax.plot(frequencies, coefficients)
                # ax.set_title(f'S_{i} vs S_{j}')
                # ax.set_xlabel('Frequency')
                ax.set_ylabel(f'$P_{{{i+1}}}$ vs $P_{{{j+1}}}$')
                plot_index += 1

    plt.tight_layout()
    plt.show()




def plot_freq_weights(file_freq_weights, granger_dict_lst, freq_tr_llst, heuristic_tr_lllst, freq_id_subsets_tr_llst, num_plots, do_show=False):
    colors = ['k', 'r', 'g', 'b']
    font_size = 20

    # Create a new figure for the frequency weights
    fig, axs = plt.subplots(num_plots, 1, figsize=(12, 8*num_plots))
    for i in range(num_plots):
        omega = freq_tr_llst[i]
        if num_plots > 1:
            axis = axs[i]
        else:
            axis = axs


        for k in range(num_plots):
            granger_dict = granger_dict_lst[k + i*num_plots]
            frequencies = list(granger_dict.keys())
            coefficients = list(granger_dict.values())
            axis.plot(frequencies, coefficients, color=colors[k % len(colors)], alpha=0.7)

        for k in range(len(omega)):
            color_lines = []
            for val in freq_id_subsets_tr_llst[i][k]:
                color_lines.append(colors[val//len(omega)])

            for h in range(len(freq_id_subsets_tr_llst[i][k])):
                # Plot the center frequency
                axis.vlines(x=omega[k][h], ymin=0, ymax=heuristic_tr_lllst[i][k][h], color=color_lines[h], linestyle='-')
                # Plot the dot at (omega[k][h], heuristic_tr_lllst[i][k][h])
                axis.plot(omega[k][h], heuristic_tr_lllst[i][k][h], color=color_lines[h], linestyle='None', marker='o')

        if i == 0:
            axis.set_ylabel('Amplitude', fontsize=font_size)
            axis.set_xlim([0, 0.5])
            axis.set_ylim([0, 1.1])
            axis.tick_params(axis='x', labelbottom=False)  # Hide x-axis labels
            axis.tick_params(axis='y', labelsize=font_size-2)
        elif i == num_plots-1:
            axis.set_ylabel('')
            axis.set_xlim([0, 0.5])
            axis.set_ylim([0, 1.1])
            axis.tick_params(axis='y', labelleft=False)  # Hide y-axis labels
            axis.tick_params(axis='x', labelsize=font_size-2)
        else:
            axis.set_ylabel('')
            axis.set_xlim([0, 0.5])
            axis.set_ylim([0, 1.1])
            axis.tick_params(axis='x', labelbottom=False)  # Hide x-axis labels
            axis.tick_params(axis='y', labelleft=False)  # Hide y-axis labels

    fig.text(0.5, 0.980, 'VMD Modes (Central Frequencies)', ha='center', fontsize=font_size)  
    fig.text(0.06, 0.008, 'Frequency', ha='center', fontsize=font_size)  
    plt.tight_layout(pad=5)  # Increase margin between subplots
    plt.savefig(file_freq_weights)
    if do_show:
        plt.show()
    plt.close()

# ***************** PLOT FUNCS

def compute_n_plot_spectrum(stream_hatmodes, stream_freqs, file_spectrum, do_show=False):
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', '#FF6347', '#8A2BE2', '#A52A2A', '#DEB887', '#5F9EA0']
    font_size = 20
    num_plots = len(stream_hatmodes)
    fig, axs = plt.subplots(num_plots, 1, figsize=(12, 8*num_plots))
    bandwidth_lst = []

    for i in range(num_plots):
        u_hat = stream_hatmodes[i]
        omega = stream_freqs[i]
        K = u_hat.shape[0]
        T = u_hat.shape[1]
        t = np.arange(1, T+1) / T
        freqs = t - 0.5 - (1/T)
        if num_plots > 1:
            axis = axs[i]
        else:
            axis = axs
        for k in range(K):
            # plot the spectrum
            axis.plot(freqs, np.abs(u_hat[k,:]), label=f'Mode {k+1}', color=colors[k % len(colors)], alpha=0.3)

            # plot the center frequency
            axis.axvline(x=omega[k], color=colors[k % len(colors)], linestyle='--')

            # compute the power spectrum
            power_spectrum = np.abs(u_hat[k,:])**2

            # compute the weighted mean frequency
            mean_freq = np.sum(freqs * power_spectrum) / np.sum(power_spectrum)

            # compute the standard deviation of the frequency distribution
            bandwidth = np.sqrt(np.sum((freqs - mean_freq)**2 * power_spectrum) / np.sum(power_spectrum))
            bandwidth_lst.append(bandwidth)

            # plot the bandwidth as a translucent column centered at omega
            axis.bar(omega[k], height=np.max(power_spectrum), width=(2/K)*bandwidth, color=colors[k % len(colors)], alpha=0.1)

        if i == 0:
            axis.set_ylabel('Amplitude', fontsize=font_size)
            axis.yaxis.set_major_formatter(plt.FuncFormatter(lambda x, _: '{:0.0e}'.format(x)))  # Format y-axis in scientific notation
            axis.set_xlim([0, 0.5])
            axis.set_ylim([0, 20000])
            axis.tick_params(axis='x', labelbottom=False)  # Hide x-axis labels
            axis.tick_params(axis='y', labelsize=font_size-2)
        elif i == num_plots-1:
            axis.set_ylabel('')
            axis.set_xlim([0, 0.5])
            axis.set_ylim([0, 20000])
            axis.tick_params(axis='y', labelleft=False)  # Hide y-axis labels
            axis.tick_params(axis='x', labelsize=font_size-2)
        else:
            axis.set_ylabel('')
            axis.set_xlim([0, 0.5])
            axis.set_ylim([0, 20000])
            axis.tick_params(axis='x', labelbottom=False)  # Hide x-axis labels
            axis.tick_params(axis='y', labelleft=False)  # Hide y-axis labels

    fig.text(0.5, 0.985, 'VMD Modes (Spectrum and Bandwidth)', ha='center', fontsize=font_size)  # Adjust y position for individual titles
    fig.text(0.06, 0.008, 'Frequency', ha='center', fontsize=font_size)  # Adjust y position for individual titles
    plt.tight_layout(pad=5)  # Increase margin between subplots
    plt.savefig(file_spectrum)
    if do_show:
        plt.show()
    plt.close()
    return bandwidth_lst





    
def plot_dots(data, do_show = False):
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', '#FF6347', '#8A2BE2', '#A52A2A', '#DEB887', '#5F9EA0']
    # Plot the data points as black circles
    for i, vec in enumerate(data.T):
        plt.scatter(vec, [0]*len(vec), color=colors[i % len(colors)])
    if do_show:
        plt.show()
    plt.close()




def plot_dots_and_subsets(data, subsets, eps, file_subsets=None, do_show = False):
    #colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k', '#FF6347', '#8A2BE2', '#A52A2A', '#DEB887', '#5F9EA0']
    colors = ['b', 'g', 'r', 'c', 'm', 'y', 'k']
    
    fig, ax = plt.subplots()
    ax.yaxis.set_visible(False)  # Remove y-axis ticks
    
    # Plot each subset in a different color
    for i, vec in enumerate(list(zip(*data))):
        plt.scatter(vec, [0]*len(vec), color=colors[i % len(colors)], s=5)

    for i, subset in enumerate(subsets):
        # Create an ellipse
        center = (np.mean(subset), 0)
        width = max(subset) - min(subset) + eps
        height = width
        ellipse = patches.Ellipse(center, width, height, edgecolor='none', facecolor='black', alpha=0.2)  # Fill the ellipse with alpha=0.2
        
        # Add the ellipse to the plot
        ax.add_patch(ellipse)
        plt.text(center[0], center[1]+.01, str(len(subset)), horizontalalignment='center', verticalalignment='center', fontsize=10, color='red')
    
    plt.axis('equal')  # Add this line to make x and y axis equal
    
    if file_subsets != None:
        plt.savefig(file_subsets)
    if do_show:
        plt.show()
    plt.close()


    





def plot_main_graphs(
                            k_mode,
                            do_scale_data_0_1,
                            num_tests,
                            models,
                            target_graph,
                            ensemble,
                            label_ensemble,
                            dir_base_1,
                            dir_base_2,
                            dir_base_3
    ):
    """
    Combines calls to plot_graphs, plot_RMSEs, and plot_losses in a single function.
    
    Parameters:
        do_scale_data_0_1 (bool): Whether to scale data to [0, 1].
        num_tests (int): Number of tests to process.
        models (list): List of model names.
        target_graph (array-like): Data to be plotted in the target graph.
        ensemble (array-like): Ensemble mode results.
        label_ensemble (str): Label for the ensemble.
        file_out_base1 (str): Base file path for graph plots.
        file_out_base2 (str): Base file path for RMSE plots.
        file_out_base3 (str): Base file path for stats plots.
     """
    # Plot the graphs
    halos = [None]*len(models)
    plot_graphs(
        do_scale_data_0_1,
        num_tests,
        models=models,
        target_graph=target_graph,
        ensemble=ensemble,
        label_ensemble=label_ensemble,
        file_out=f"{dir_base_1}/mode_{k_mode}",
        halos=halos
    )

    # Plot RMSEs
    plot_RMSEs(
        num_tests,
        models=models,
        target_graph=target_graph,
        ensemble=ensemble,
        file_out=f"{dir_base_2}/mode_{k_mode}"
    )

    # Plot losses
    plot_losses(
        models=models,
        file_out=f"{dir_base_3}/mode_{k_mode}"
    )



# Print or visualize final weights for a specific layer
def plot_final_weights(final_weights, layer_index, weight_name, file):
    """
    Plot final weights of a specific layer.

    Args:
        final_weights: List of final weights (from model.get_weights()).
        layer_index: Index of the layer in the model.layers list.
        weight_name: 'kernel', 'recurrent_kernel', or 'bias' for LSTM.
    """
    lstm_weight_mapping = {
        'kernel': 0,
        'recurrent_kernel': 1,
        'bias': 2
    }
    weight_pos = lstm_weight_mapping[weight_name]
    
    # Extract the specific weights
    weights = final_weights[layer_index][weight_pos]
    
    # Plot the weights
    plt.figure(figsize=(8, 5))
    plt.imshow(weights, aspect='auto', cmap='viridis')
    plt.colorbar()
    plt.title(f'Final {weight_name.capitalize()} Weights in Layer {layer_index}')
    plt.xlabel('Columns (Units)')
    plt.ylabel('Rows (Inputs)')
    plt.savefig(file)

    # Extract weights for the LSTM layer(s)
def plot_weights_evolution(weight_history, layer_index, weight_name, file):
    """
    Plot the evolution of weights for a specific layer and specific weights.

    Args:
        weight_history: List of weights per epoch (from WeightHistory callback).
        layer_index: Index of the layer in the model.layers list.
        weight_name: 'kernel', 'recurrent_kernel', or 'bias' (specific to LSTM).
    """
    # Map LSTM weight names to positions in the get_weights() list
    lstm_weight_mapping = {
        'kernel': 0,
        'recurrent_kernel': 1,
        'bias': 2
    }
    
    weight_pos = lstm_weight_mapping[weight_name]
    
    # Extract weights for the chosen LSTM layer
    weights_evolution = [
        weight_history[epoch][layer_index][weight_pos]  # Layer weights
        for epoch in range(len(weight_history))
    ]
    
    # Convert to a numpy array for easier manipulation
    weights_evolution = np.array(weights_evolution)#[:4] # [:4] is a 'tmp pao'
    
    # Plot the weights (reshape as necessary for visualization)
    plt.figure(figsize=(10, 6))
    for i in range(weights_evolution.shape[-1]):  # Plot for each weight (column)
        plt.plot(range(weights_evolution.shape[0]), weights_evolution[:, :, i].mean(axis=1), label=f'Weight {i}')
    
    plt.title(f'{weight_name.capitalize()} Evolution in Layer {layer_index}')
    plt.xlabel('Epochs')
    plt.ylabel('Weight Value (Mean)')
    #plt.legend()
    plt.savefig(file)



# def plot_graph_differences(all_signals, all_labels, file_out, do_show=False):
#     """
#     Plot absolute differences between all pairs of signals.
    
#     Parameters:
#     -----------
#     all_signals : list
#         List of (nsteps, 1) numpy arrays containing signal values
#     all_labels : list
#         List of strings identifying each signal
#     file_out : str
#         Path where to save the resulting plot
#     do_show : bool, optional
#         Whether to display the plot (default: False)
#     """
#     # Get all possible pairs of signals and their labels
#     signal_pairs = list(combinations(range(len(all_signals)), 2))
    
#     # Create figure with appropriate size
#     plt.figure(figsize=(12, 8))
    
#     # Plot absolute difference for each pair
#     for i, (idx1, idx2) in enumerate(signal_pairs):
#         # Compute absolute difference
#         diff = np.abs(all_signals[idx1] - all_signals[idx2])
        
#         # Create label for the difference
#         diff_label = f"|{all_labels[idx1]} - {all_labels[idx2]}|"
        
#         # Plot the difference
#         plt.plot(diff, label=diff_label)
    
#     # Customize the plot
#     plt.xlabel('Time Steps')
#     plt.ylabel('Absolute Difference')
#     plt.title('Absolute Differences Between Signal Pairs')
#     plt.grid(True)
#     plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
#     # Adjust layout to prevent legend cropping
#     plt.tight_layout()
    
#     # Save the plot
#     plt.savefig(file_out, bbox_inches='tight')
    
#     # Show if requested
#     if do_show:
#         plt.show()
    
#     # Close the figure to free memory
#     plt.close()



# def apply_low_pass_filter(signal, n_taps):
#     """
#     Apply a simple moving average low pass filter to the signal.
    
#     Parameters:
#     -----------
#     signal : numpy.ndarray
#         Input signal to filter
#     n_taps : int
#         Number of taps for the filter (window size for moving average)
        
#     Returns:
#     --------
#     numpy.ndarray
#         Filtered signal
#     """
#     if n_taps <= 1:
#         return signal
    
#     # Create filter coefficients (simple moving average)
#     coefficients = np.ones(n_taps) / n_taps
    
#     # Apply filtering using convolution
#     filtered_signal = np.convolve(signal.flatten(), coefficients, mode='valid')
    
#     # Pad the signal to maintain the same length
#     pad_size = len(signal) - len(filtered_signal)
#     pad_left = pad_size // 2
#     pad_right = pad_size - pad_left
#     filtered_signal = np.pad(filtered_signal, (pad_left, pad_right), mode='edge')
    
#     return filtered_signal


def apply_low_pass_filter(signal, n_taps):
    """
    Apply a simple moving average low pass filter to the signal.
    
    Parameters:
    -----------
    signal : numpy.ndarray
        Input signal to filter
    n_taps : int
        Number of taps for the filter (window size for moving average)
        
    Returns:
    --------
    numpy.ndarray
        Filtered signal
    """
    if n_taps <= 1:
        return signal
    
    # Create filter coefficients (simple moving average)
    coefficients = np.ones(n_taps) / n_taps
    
    # Convolve with 'same' mode to keep the output size consistent
    filtered_signal = np.convolve(signal.flatten(), coefficients, mode='same')
    
    return filtered_signal


def plot_graph_differences_old(all_signals, all_labels, file_out, n_taps=1, do_show=False):
    """
    Plot absolute differences between all pairs of signals.
    
    Parameters:
    -----------
    all_signals : list
        List of (nsteps, 1) numpy arrays containing signal values
    all_labels : list
        List of strings identifying each signal
    file_out : str
        Path where to save the resulting plot
    n_taps : int, optional
        Number of taps for the low pass filter (default: 1)
    do_show : bool, optional
        Whether to display the plot (default: False)
    """
    # Apply low pass filter to all signals if n_taps > 1
    filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
    # Get all possible pairs of signals and their labels
    signal_pairs = list(combinations(range(len(filtered_signals)), 2))
    
    # Create figure with appropriate size
    plt.figure(figsize=(12, 8))
    
    # Plot absolute difference for each pair
    for i, (idx1, idx2) in enumerate(signal_pairs):
        # Compute absolute difference
        diff = np.abs(filtered_signals[idx1] - filtered_signals[idx2])
        
        # Create label for the difference
        diff_label = f"|{all_labels[idx1]} - {all_labels[idx2]}|"
        if n_taps > 1:
            diff_label += f" (filtered, {n_taps} taps)"
            
        # Plot the difference
        plt.plot(diff, label=diff_label)
    
    # Customize the plot
    plt.xlabel('Time Steps')
    plt.ylabel('Absolute Difference')
    title = 'Absolute Differences Between Signal Pairs'
    if n_taps > 1:
        title += f'\n(Low Pass Filtered: {n_taps} taps)'
    plt.title(title)
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Adjust layout to prevent legend cropping
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(file_out, bbox_inches='tight')
    
    # Show if requested
    if do_show:
        plt.show()
        
    # Close the figure to free memory
    plt.close()




# def apply_low_pass_filter(signal, n_taps):
#     """Apply a simple moving average low-pass filter."""
#     if n_taps <= 1:
#         return signal
    
#     filtered = np.zeros_like(signal)
#     for i in range(len(signal)):
#         if i < n_taps:
#             filtered[i] = np.mean(signal[:i+1])
#         else:
#             filtered[i] = np.mean(signal[i-n_taps+1:i+1])
#     return filtered

def exponential_growth(x, a, b, c):
    """Exponential growth function for curve fitting: a * exp(b * x) + c"""
    return a * np.exp(b * x) + c

def plot_graph_differences(all_signals, all_labels, file_out, n_taps=1, do_show=False):
    """
    Plot absolute differences between all pairs of signals.
    Parameters:
    -----------
    all_signals : list
        List of (nsteps, 1) numpy arrays containing signal values
    all_labels : list
        List of strings identifying each signal
    file_out : str
        Path where to save the resulting plot
    n_taps : int, optional
        Number of taps for the low pass filter (default: 1)
    do_show : bool, optional
        Whether to display the plot (default: False)
    """
    # Apply low pass filter to all signals if n_taps > 1
    filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
    # Get all possible pairs of signals and their labels
    signal_pairs = list(combinations(range(len(filtered_signals)), 2))
    
    # Create figure with appropriate size
    plt.figure(figsize=(12, 8))
    
    # Plot absolute difference for each pair
    for i, (idx1, idx2) in enumerate(signal_pairs):
        # Compute absolute difference
        diff = np.abs(filtered_signals[idx1] - filtered_signals[idx2])
        
        # Create label for the difference
        diff_label = f"|{all_labels[idx1]} - {all_labels[idx2]}|"
        if n_taps > 1:
            diff_label += f" (filtered, {n_taps} taps)"
            
        # Plot the difference
        plt.plot(diff, label=diff_label)
    
    # Customize the plot
    plt.xlabel('Time Steps')
    plt.ylabel('Absolute Difference')
    title = 'Absolute Differences Between Signal Pairs'
    if n_taps > 1:
        title += f'\n(Low Pass Filtered: {n_taps} taps)'
    plt.title(title)
    plt.grid(True)
    plt.legend(bbox_to_anchor=(1.05, 1), loc='upper left')
    
    # Adjust layout to prevent legend cropping
    plt.tight_layout()
    
    # Save the plot
    plt.savefig(file_out, bbox_inches='tight')
    
    # Show if requested
    if do_show:
        plt.show()
        
    # Close the figure to free memory
    plt.close()

def plot_variance_and_chaos_analysis(all_signals, all_labels, file_out, 
                                    only_algorithms=True, reference_idx=None, 
                                    n_taps=1, do_show=False, log_transform=True,
                                    compare_methods=True):
    """
    Plot variance across algorithms and compare growth rate to theoretical chaos expectations.
    
    Parameters:
    -----------
    all_signals : list
        List of (nsteps, 1) numpy arrays containing signal values
    all_labels : list
        List of strings identifying each signal
    file_out : str
        Path where to save the resulting plot
    only_algorithms : bool, optional
        If True, exclude the observed signal from variance calculation (default: True)
    reference_idx : int, optional
        Index of the reference/observed signal (default: None)
    n_taps : int, optional
        Number of taps for the low pass filter (default: 1)
    do_show : bool, optional
        Whether to display the plot (default: False)
    """
    # Apply low pass filter to all signals if n_taps > 1
    filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
    # Number of subplots depends on whether we're comparing methods
    n_rows = 2
    
    # Create figure with multiple subplots
    fig, axs = plt.subplots(n_rows, 1, figsize=(12, 6 * n_rows))
    
    # Method 1: Variance across algorithms (excluding observation)
    if only_algorithms and reference_idx is not None:
        algorithm_indices = [i for i in range(len(filtered_signals)) if i != reference_idx]
        algorithm_signals = [filtered_signals[i] for i in algorithm_indices]
        algorithm_labels = [all_labels[i] for i in algorithm_indices]
    else:
        algorithm_signals = filtered_signals
        algorithm_labels = all_labels
    
    signals_array = np.array(algorithm_signals)
    
    # Calculate variance across algorithms at each time step
    variance_across_algorithms = np.var(signals_array, axis=0)
    
    # Calculate other divergence metrics
    mean_absolute_deviation = np.mean(np.abs(signals_array - np.mean(signals_array, axis=0)), axis=0)
    max_deviation = np.max(np.abs(signals_array - np.mean(signals_array, axis=0)), axis=0)
    
    # Method 2: Variance relative to observation
    variance_to_observation = None
    if reference_idx is not None:
        reference_signal = filtered_signals[reference_idx]
        # Calculate squared deviation from observation for each algorithm
        sq_dev_from_obs = np.array([(sig - reference_signal)**2 for sig in algorithm_signals])
        # Mean of squared deviations = variance relative to observation
        variance_to_observation = np.mean(sq_dev_from_obs, axis=0)
    
    # Select which variance to use for primary analysis
    if compare_methods and variance_to_observation is not None:
        # Use variance to observation
        variance_over_time = variance_to_observation
    else:
        # Use variance accross algorithms
        variance_over_time = variance_across_algorithms
    
    # Plot variance over time
    axs[0].plot(variance_across_algorithms, 'b-', label='Variance across algorithms')
    axs[0].plot(mean_absolute_deviation, 'g--', label='Mean absolute deviation')
    axs[0].plot(max_deviation, 'r:', label='Maximum deviation')
    
    if variance_to_observation is not None:
        axs[0].plot(variance_to_observation, 'm-', label='Variance to observation')
    
    axs[0].set_xlabel('Time Steps')
    axs[0].set_ylabel('Divergence Measure')
    axs[0].set_title('Algorithm Divergence Measures Over Time')
    axs[0].grid(True)
    axs[0].legend()
    
    # Fit exponential curve to variance data to check for chaotic behavior
    # Skip initial points (burn-in period) and avoid fitting to zero values
    thsh = 10#0 #
    start_idx = max(thsh, int(len(variance_over_time) * 0.1))
    valid_indices = np.where(variance_over_time[start_idx:] > 1e-10)[0] + start_idx
    
    # Add alternative analysis methods
    # 1. Log-transform analysis to check for exponential behavior
    if log_transform and len(valid_indices) > 10:
        log_y = np.log(variance_over_time[valid_indices])
        # Linear fit on log-transformed data - if exponential, this should be a straight line
        x_log = valid_indices
        z = np.polyfit(x_log, log_y, 1)
        lyapunov_from_log = z[0]  # Slope of log-linear fit approximates Lyapunov exponent
    
    if len(valid_indices) > 10:  # Need enough points for a meaningful fit
        x_data = valid_indices
        y_data = variance_over_time[valid_indices]
        
        try:
            # Try to fit exponential growth model with more robust initial guesses and bounds
            initial_amplitude = np.mean(y_data[:5]) if len(y_data) >= 5 else y_data[0]
            # Estimate growth rate from the first and last points
            if len(y_data) > 10:
                est_growth_rate = np.log(y_data[-1] / max(y_data[0], 1e-10)) / (len(y_data) - 1)
                est_growth_rate = max(0.001, min(est_growth_rate, 1.0))  # Constrain to reasonable values
            else:
                est_growth_rate = 0.1
                
            popt, pcov = curve_fit(exponential_growth, x_data, y_data, 
                                   p0=[initial_amplitude, est_growth_rate, 0], 
                                   bounds=([0, 0.0001, -np.inf], [np.inf, 2.0, np.inf]),
                                   maxfev=20000)
            
            # Generate fitted curve
            x_fit = np.linspace(min(x_data), len(variance_over_time)-1, 1000)
            y_fit = exponential_growth(x_fit, *popt)
            
            # Plot the fit on log scale to check for exponential behavior
            axs[1].semilogy(x_data, y_data, 'bo', alpha=0.5, label='Variance data')
            axs[1].semilogy(x_fit, y_fit, 'r-', label=f'Exp fit: {popt[0]:.2e}·exp({popt[1]:.4f}·t) + {popt[2]:.2e}')
            
            # The coefficient popt[1] is the growth rate, related to Lyapunov exponent
            lambda_approx = popt[1]
            
            axs[1].set_xlabel('Time Steps')
            axs[1].set_ylabel('Variance (log scale)')
            axs[1].set_title(f'Exponential Growth Analysis (λ ≈ {lambda_approx:.4f})')
            
            # Add theoretical reference lines
            if lambda_approx > 0:
                # Add lines showing doubling time
                doubling_time = np.log(2) / lambda_approx if lambda_approx > 0 else float('inf')
                axs[1].text(0.02, 0.95, f"Doubling time: {doubling_time:.1f} steps", 
                          transform=axs[1].transAxes, bbox=dict(facecolor='white', alpha=0.8))
                
                # Predictability horizon estimation (when variance exceeds a threshold)
                threshold = 0.5 * (max(y_data) - min(y_data)) + min(y_data)
                horizon_steps = np.log(threshold / popt[0]) / lambda_approx if lambda_approx > 0 else float('inf')
                
                axs[1].text(0.02, 0.85, f"Est. predictability horizon: {horizon_steps:.1f} steps", 
                          transform=axs[1].transAxes, bbox=dict(facecolor='white', alpha=0.8))
                
                # Is the system chaotic based on Lyapunov exponent?
                chaos_status = "Likely chaotic" if lambda_approx > 0.01 else "Weakly chaotic or non-chaotic"
                axs[1].text(0.02, 0.75, f"System status: {chaos_status}", 
                          transform=axs[1].transAxes, bbox=dict(facecolor='white', alpha=0.8))
        except:
            axs[1].text(0.5, 0.5, "Could not fit exponential model to the data", 
                      ha='center', transform=axs[1].transAxes, bbox=dict(facecolor='red', alpha=0.1))
    else:
        axs[1].text(0.5, 0.5, "Insufficient valid data points for exponential fitting", 
                  ha='center', transform=axs[1].transAxes, bbox=dict(facecolor='yellow', alpha=0.1))
    
    axs[1].grid(True)
    axs[1].legend()
    
    plt.tight_layout()
    plt.savefig(file_out, bbox_inches='tight')
    
    if do_show:
        plt.show()
    
    plt.close()
    
    return

# def analyze_predictability_horizon(all_signals, all_labels, reference_idx, 
#                                   threshold_percentile=60, n_taps=1):
#     """
#     Analyze and estimate the predictability horizon by comparing algorithm predictions
#     to the reference/observed signal.
    
#     Parameters:
#     -----------
#     all_signals : list
#         List of (nsteps, 1) numpy arrays containing signal values
#     all_labels : list
#         List of strings identifying each signal
#     reference_idx : int
#         Index of the reference/observed signal
#     threshold_percentile : float, optional
#         Percentile threshold for determining predictability horizon (default: 95)
#     n_taps : int, optional
#         Number of taps for the low pass filter (default: 1)
    
#     Returns:
#     --------
#     dict
#         Dictionary containing predictability horizons and related metrics
#     """
#     # Apply low pass filter to all signals if n_taps > 1
#     filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
#     # Get the reference/observed signal
#     reference_signal = filtered_signals[reference_idx]
    
#     # Get algorithm signals (excluding reference)
#     algorithm_indices = [i for i in range(len(filtered_signals)) if i != reference_idx]
#     algorithm_signals = [filtered_signals[i] for i in algorithm_indices]
#     algorithm_labels = [all_labels[i] for i in algorithm_indices]
    
#     # Calculate errors between each algorithm and the reference
#     errors = [np.abs(alg_signal - reference_signal) for alg_signal in algorithm_signals]
    
#     # Calculate average error across algorithms
#     avg_error = np.mean(errors, axis=0)
    
#     # Calculate the threshold for predictability horizon
#     # (when error exceeds a certain percentile of the maximum error)
#     threshold = np.percentile(avg_error, threshold_percentile)
    
#     # Find horizons for each algorithm and the average
#     horizons = {}
#     for i, error in enumerate(errors):
#         # Find the first index where error exceeds threshold
#         horizon_indices = np.where(error > threshold)[0]
#         if len(horizon_indices) > 0:
#             horizons[algorithm_labels[i]] = horizon_indices[0]
#         else:
#             horizons[algorithm_labels[i]] = len(error)  # Never exceeds threshold
    
#     # Average horizon across algorithms
#     horizons['Average'] = int(np.mean(list(horizons.values())))
    
#     # Try to fit exponential to average error to estimate Lyapunov-like divergence
#     try:
#         # Skip initial burn-in period
#         start_idx = max(5, int(len(avg_error) * 0.05))
#         x_data = np.arange(start_idx, len(avg_error))
#         y_data = avg_error[start_idx:]
        
#         # Fit exponential growth
#         popt, _ = curve_fit(exponential_growth, x_data, y_data, 
#                           p0=[0.01, 0.1, 0], 
#                           bounds=([0, 0, -np.inf], [np.inf, np.inf, np.inf]), 
#                           maxfev=10000)
        
#         horizons['Exponential growth rate'] = popt[1]
#         horizons['Estimated Lyapunov-like exponent'] = popt[1]
        
#         # Calculate doubling time of error
#         if popt[1] > 0:
#             horizons['Error doubling time'] = np.log(2) / popt[1]
#         else:
#             horizons['Error doubling time'] = float('inf')
            
#     except:
#         horizons['Exponential growth rate'] = None
#         horizons['Estimated Lyapunov-like exponent'] = None
#         horizons['Error doubling time'] = None
    
#     return horizons


# def analyze_predictability_horizon(all_signals, all_labels, reference_idx, 
#                                   threshold_percentile=60, n_taps=1):
#     # Apply low pass filter to all signals if n_taps > 1
#     filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
#     # Get the observed signal
#     reference_signal = filtered_signals[reference_idx]
    
#     # Get forecasting
#     algorithm_indices = [i for i in range(len(filtered_signals)) if i != reference_idx]
#     algorithm_signals = [filtered_signals[i] for i in algorithm_indices]
#     algorithm_labels = [all_labels[i] for i in algorithm_indices]
    
#     errors = [np.abs(alg_signal - reference_signal) for alg_signal in algorithm_signals]
#     avg_error = np.mean(errors, axis=0)

#     std_threshold = avg_error.mean() + 2 * avg_error.std()

    
#     threshold = np.percentile(avg_error, threshold_percentile)
    
#     # Find horizons for each algorithm and the average
#     horizons = {}
#     for i, error in enumerate(errors):
#         # Find the first index where error exceeds threshold
#         horizon_indices = np.where(error > threshold)[0]
#         if len(horizon_indices) > 0:
#             horizons[algorithm_labels[i]] = horizon_indices[0]
#         else:
#             horizons[algorithm_labels[i]] = len(error)  # Never exceeds threshold
    
#     # Average horizon across algorithms
#     horizons['Average'] = int(np.mean(list(horizons.values())))
    
    
#     return horizons


def analyze_predictability_horizon_(all_signals, all_labels, reference_idx, 
                                  threshold_percentile=50, n_taps=1, use_mase=False, window_size=5):
    """
    Analyze the predictability horizon for forecasting signals, with optional MASE-based method.

    Parameters:
    -----------
    all_signals : list
        List of (nsteps, 1) numpy arrays containing signal values.
    all_labels : list
        List of strings identifying each signal.
    reference_idx : int
        Index of the reference/observed signal.
    threshold_percentile : float, optional
        Percentile threshold for the original method (default: 60).
    n_taps : int, optional
        Number of taps for the low pass filter (default: 1).
    use_mase : bool, optional
        Whether to use the MASE-based method (default: False).
    window_size : int, optional
        Size of the sliding window for integration (default: 5).

    Returns:
    --------
    horizons : dict
        Dictionary with the predictability horizon for each algorithm
        and the average horizon across all algorithms.
    """
    # Apply low pass filter to all signals if n_taps > 1
    filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
    # Get the observed signal
    reference_signal = filtered_signals[reference_idx]
    
    # Get forecasting signals and labels
    algorithm_indices = [i for i in range(len(filtered_signals)) if i != reference_idx]
    algorithm_signals = [filtered_signals[i] for i in algorithm_indices]
    algorithm_labels = [all_labels[i] for i in algorithm_indices]
    
    # Calculate absolute errors
    errors = [np.abs(alg_signal - reference_signal) for alg_signal in algorithm_signals]
    ave_algs = np.mean(algorithm_signals, axis=0)
    errors = [np.abs(alg_signal - ave_algs) for alg_signal in algorithm_signals]

    avg_error = np.mean(errors, axis=0)

    # Initialize horizons dictionary
    horizons = {}

    if use_mase:
        # MASE-based method
        naive_forecast = np.roll(reference_signal, 1)  # Naive forecast (e.g., random walk)
        naive_forecast[0] = reference_signal[0]       # Adjust for the first value

        mase_denominator = np.mean(np.abs(reference_signal[1:] - naive_forecast[1:]))
        
        for i, error in enumerate(errors):
            # Compute cumulative MASE over a sliding window
            mase = np.cumsum(error) / (mase_denominator * np.arange(1, len(error)+1))
            rolling_mean_mase = np.convolve(mase, np.ones(window_size)/window_size, mode='valid')
            
            horizon_indices = np.where(rolling_mean_mase > 1.0)[0]  # Threshold for MASE is 1.0
            if len(horizon_indices) > 0:
                horizons[algorithm_labels[i]] = horizon_indices[0] + window_size // 2  # Adjust for window
            else:
                horizons[algorithm_labels[i]] = len(error)
    else:
        # Percentile-based method
        threshold = np.percentile(avg_error, threshold_percentile)
        
        for i, error in enumerate(errors):
            # Find the first index where error exceeds threshold
            horizon_indices = np.where(error > threshold)[0]
            if len(horizon_indices) > 0:
                horizons[algorithm_labels[i]] = horizon_indices[0]
            else:
                horizons[algorithm_labels[i]] = len(error)  # Never exceeds threshold

    # Calculate average horizon across algorithms
    horizons['Average'] = int(np.mean(list(horizons.values())))

    return horizons



def analyze_predictability_horizon_old(all_signals, all_labels, reference_idx, threshold_percentile=50, use_obs = True):
    """
    Analyze the predictability horizon for forecasting signals, with optional MASE-based method.

    Parameters:
    -----------
    """
    
    # Get the observed signal
    reference_signal = all_signals[reference_idx]
    
    # Get forecasting signals and labels
    algorithm_indices = [i for i in range(len(all_signals)) if i != reference_idx]
    algorithm_signals = [all_signals[i] for i in algorithm_indices]
    algorithm_labels = [all_labels[i] for i in algorithm_indices]
    
    # Calculate absolute errors
    if use_obs:
        errors = [np.abs(alg_signal - reference_signal) for alg_signal in algorithm_signals]
    else:
        ave_algs = np.mean(algorithm_signals, axis=0)
        errors = [np.abs(alg_signal - ave_algs) for alg_signal in algorithm_signals]

    avg_error = np.squeeze(np.mean(errors, axis=0))

    # Initialize horizons dictionary
    horizons = {}

    # Percentile-based method
    #threshold = np.percentile(avg_error, threshold_percentile)
    # Apply low pass filter to all signals if n_taps > 1
    n_taps = 1
    filtered_errors = apply_low_pass_filter(avg_error, n_taps)

    # Compute first derivative of each filtered signal
    err_dev = np.abs(np.gradient(avg_error))

    # Define a threshold for significant jumps (adjust based on your data)
    threshold_jump = np.std(err_dev)  # Example: standard deviation

    # Find the first index where err_dev exceeds the threshold
    jump_indices = np.where(np.abs(np.diff(apply_low_pass_filter(err_dev, n_taps))) > threshold_jump)[0]

    # Get the lowest index if any jumps exist
    #significant_jump_index = jump_indices[0] if len(jump_indices) > 0 else len(avg_error)    
    for i, error in enumerate(errors):
        # Find the first index where error exceeds threshold
        horizons[algorithm_labels[i]] = jump_indices[0] if len(jump_indices) > 0 else len(avg_error)

    # for i, error in enumerate(errors):
    #     # Find the first index where error exceeds threshold
    #     horizon_indices = np.where(error > threshold)[0]
    #     if len(horizon_indices) > 0:
    #         horizons[algorithm_labels[i]] = horizon_indices[0]
    #     else:
    #         horizons[algorithm_labels[i]] = len(error)  # Never exceeds threshold

    # Calculate average horizon across algorithms
    horizons['Average'] = int(np.mean(list(horizons.values())))

    return horizons


# def analyze_predictability_horizon(all_signals, all_labels, reference_idx):
#     """
#     Analyze the predictability horizon for forecasting signals, with optional MASE-based method.

#     """
    
    
#     # Get forecasting signals and labels
#     algorithm_indices = [i for i in range(len(all_signals)) if i != reference_idx]
#     algorithm_signals = [all_signals[i] for i in algorithm_indices]
#     algorithm_labels = [all_labels[i] for i in algorithm_indices]
    
#     # Calculate absolute errors
#     ave_algs = np.mean(algorithm_signals, axis=0)
#     errors = [np.abs(alg_signal - ave_algs) for alg_signal in algorithm_signals]

#     avg_error = np.squeeze(np.mean(errors, axis=0))

#     # Initialize horizons dictionary
#     horizons = {}


#     # Compute derivative of each filtered signal
#     err_dev = np.gradient(avg_error)

#     # Define a threshold for significant jumps (adjust based on data)
#     threshold_jump = np.std(err_dev) 

#     abs_err_dev = np.abs(err_dev)

#     # Find the first index where err_dev exceeds the threshold
#     jump_indices = np.where(abs_err_dev >= threshold_jump)[0]

#     # Get the lowest index if any jumps exist    
#     for i, error in enumerate(errors):
#         # Find the first index where error exceeds threshold
#         horizons[algorithm_labels[i]] = jump_indices[0] if len(jump_indices) > 0 else len(avg_error)


#     # Calculate average horizon across algorithms
#     horizons['Average'] = int(np.mean(list(horizons.values())))

#     return horizons


# def analyze_predictability_horizon(all_signals, all_labels, reference_idx):
#     """
#     Analyze the predictability horizon for forecasting signals, with optional MASE-based method.

#     """
    
    
#     # Get forecasting signals and labels
#     algorithm_indices = [i for i in range(len(all_signals)) if i != reference_idx]
#     algorithm_signals = [all_signals[i] for i in algorithm_indices]
#     algorithm_labels = [all_labels[i] for i in algorithm_indices]
    
#     # Calculate absolute errors
#     ave_algs = np.mean(algorithm_signals, axis=0)
#     errors = [np.squeeze(np.abs(alg_signal - ave_algs)) for alg_signal in algorithm_signals]

#     #avg_error = np.squeeze(np.mean(errors, axis=0))

#     # Initialize horizons dictionary
#     horizons = {}


#     # Compute derivative of each filtered signal
#     err_devs = [np.gradient(error) for error in errors]

#     # Define a threshold for significant jumps (adjust based on data)
#     thresholds = [np.std(err_dev) for err_dev in err_devs]

#     abs_err_devs = [np.abs(err_dev) for err_dev in err_devs]


#     # Get the lowest index if any jumps exist    
#     for i, abs_err_dev in enumerate(abs_err_devs):
#         # Find the first index where error exceeds threshold
#         indices = np.where(abs_err_dev >= thresholds[i])[0]
#         horizons[algorithm_labels[i]] = indices[0] if len(indices) > 0 else len(abs_err_dev)


#     # Calculate average horizon across algorithms
#     horizons['Average'] = int(np.mean(list(horizons.values())))

#     return horizons

def analyze_predictability_horizon(all_signals, all_labels, reference_idx):
    """
    Analyze the predictability horizon for forecasting signals, using MAD-based thresholds.
    """

    # Get forecasting signals and labels
    algorithm_indices = [i for i in range(len(all_signals)) if i != reference_idx]
    algorithm_signals = [all_signals[i] for i in algorithm_indices]
    algorithm_labels = [all_labels[i] for i in algorithm_indices]

    # Calculate absolute errors
    ave_algs = np.mean(algorithm_signals, axis=0)
    errors = [np.squeeze(np.abs(alg_signal - ave_algs)) for alg_signal in algorithm_signals]

    # Initialize horizons dictionary
    horizons = {}

    # Compute derivative of each error signal
    err_devs = [np.gradient(error) for error in errors]

    # Compute MAD for each derivative and convert to an estimated std dev
    thresholds = []
    for err_dev in err_devs:
        median_err_dev = np.median(err_dev)
        mad = np.median(np.abs(err_dev - median_err_dev))
        scaled_mad = 1.4826 * mad  # Convert MAD to an estimator of std deviation
        thresholds.append(scaled_mad)

    #abs_err_devs = [np.abs(err_dev) for err_dev in err_devs]

    # Find the first index where the absolute derivative exceeds the MAD-based threshold
    for i, abs_err_dev in enumerate(err_devs):
        indices = np.where(abs_err_dev >= thresholds[i])[0]
        horizons[algorithm_labels[i]] = indices[0] if len(indices) > 0 else len(abs_err_dev)

    # Calculate average horizon across algorithms
    horizons['Average'] = int(np.mean(list(horizons.values())))

    return horizons


def compute_growth_rate_by_windows(signal_variance, window_size=10, overlap=5):
    """
    Compute local growth rates by sliding windows to identify changing chaotic dynamics.
    
    Parameters:
    -----------
    signal_variance : numpy.ndarray
        Variance of signals over time
    window_size : int, optional
        Size of each window (default: 10)
    overlap : int, optional
        Overlap between consecutive windows (default: 5)
        
    Returns:
    --------
    tuple
        (window_centers, growth_rates) - time points and estimated local growth rates
    """
    if len(signal_variance) < window_size * 2:
        return [], []
    
    window_centers = []
    growth_rates = []
    
    for i in range(0, len(signal_variance) - window_size, window_size - overlap):
        window_data = signal_variance[i:i+window_size]
        if np.all(window_data <= 0):  # Skip windows with non-positive values
            continue
            
        # Use log ratio of last to first point in window to estimate growth rate
        if window_data[0] > 0 and window_data[-1] > 0:
            growth_rate = np.log(window_data[-1] / window_data[0]) / window_size
            window_centers.append(i + window_size // 2)
            growth_rates.append(growth_rate)
    
    return np.array(window_centers), np.array(growth_rates)

def plot_local_growth_rates(all_signals, all_labels, file_out, reference_idx=None, 
                           only_algorithms=True, n_taps=1, window_size=10, overlap=5,
                           do_show=False):
    """
    Analyze local growth rates in algorithm divergence to detect onset of chaotic dynamics.
    
    Parameters:
    -----------
    all_signals : list
        List of (nsteps, 1) numpy arrays containing signal values
    all_labels : list
        List of strings identifying each signal
    file_out : str
        Path where to save the resulting plot
    reference_idx : int, optional
        Index of the reference/observed signal (default: None)
    only_algorithms : bool, optional
        If True, exclude the observed signal from variance calculation (default: True)
    n_taps : int, optional
        Number of taps for the low pass filter (default: 1)
    window_size : int, optional
        Size of each analysis window (default: 10)
    overlap : int, optional
        Overlap between consecutive windows (default: 5)
    do_show : bool, optional
        Whether to display the plot (default: False)
    """
    # Apply low pass filter to all signals if n_taps > 1
    def apply_low_pass_filter(signal, n_taps):
        if n_taps <= 1:
            return signal
        
        filtered = np.zeros_like(signal)
        for i in range(len(signal)):
            if i < n_taps:
                filtered[i] = np.mean(signal[:i+1])
            else:
                filtered[i] = np.mean(signal[i-n_taps+1:i+1])
        return filtered
    
    filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
    # Determine which signals to include in variance calculation
    if only_algorithms and reference_idx is not None:
        algorithm_indices = [i for i in range(len(filtered_signals)) if i != reference_idx]
        algorithm_signals = [filtered_signals[i] for i in algorithm_indices]
    else:
        algorithm_signals = filtered_signals
    
    # Convert to numpy array for easier calculations
    signals_array = np.array(algorithm_signals)
    
    # Calculate variance across algorithms at each time step
    variance_over_time = np.var(signals_array, axis=0)
    
    # Compute local growth rates
    window_centers, growth_rates = compute_growth_rate_by_windows(
        variance_over_time, window_size=window_size, overlap=overlap
    )
    
    if len(window_centers) < 3:
        print("Not enough windows to compute meaningful growth rates")
        return None
    
    # Create figure
    fig, axs = plt.subplots(3, 1, figsize=(12, 14))
    
    # Plot 1: Original variance
    axs[0].plot(variance_over_time, 'b-')
    #axs[0].set_xlabel('Time Steps')
    axs[0].set_ylabel('Variance')
    axs[0].set_title('Variance Across Algorithms')
    axs[0].grid(True)
    
    # Plot 2: Local growth rates
    axs[1].plot(window_centers, growth_rates, 'ro-')
    axs[1].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    #axs[1].set_xlabel('Time Steps')
    axs[1].set_ylabel('Local Growth Rate')
    axs[1].set_title('Local Growth Rates (Positive Values Indicate Chaotic Dynamics)')
    axs[1].grid(True)
    
    # Plot 3: Cumulative growth rate
    cumulative_growth = np.cumsum(growth_rates) / np.arange(1, len(growth_rates) + 1)
    axs[2].plot(window_centers, cumulative_growth, 'go-')
    axs[2].axhline(y=0, color='k', linestyle='--', alpha=0.5)
    
    # Determine the onset of chaos (where cumulative growth becomes consistently positive)
    if len(cumulative_growth) > 5:
        # Use moving average to smooth
        smooth_cumulative = np.convolve(cumulative_growth, np.ones(5)/5, mode='valid')
        smooth_centers = window_centers[2:-2] if len(window_centers) > 4 else window_centers
        
        # Find where smoothed curve crosses zero from below
        crossings = np.where(np.diff(np.signbit(smooth_cumulative)) & ~np.signbit(smooth_cumulative[1:]))[0]
        
        if len(crossings) > 0:
            chaos_onset = smooth_centers[crossings[-1]]
            axs[2].axvline(x=chaos_onset, color='r', linestyle='-', alpha=0.7, 
                         label=f'Chaos onset at step {chaos_onset}')
            axs[2].legend()
    
    axs[2].set_xlabel('Time Steps')
    axs[2].set_ylabel('Cumulative Avg Growth Rate')
    axs[2].set_title('Cumulative Average Growth Rate (Threshold for Chaos)')
    axs[2].grid(True)
    
    # Add overall summary metrics
    mean_growth = np.mean(growth_rates)
    median_growth = np.median(growth_rates)
    positive_frac = np.sum(growth_rates > 0) / len(growth_rates)
    
    summary = (
        f"Mean growth rate: {mean_growth:.4f} (Positive: Chaotic, Negative: Stable)\n"
        f"Median growth rate: {median_growth:.4f}\n"
        f"Fraction of positive growth rates: {positive_frac:.2f}\n"
        f"System characterization: {'Likely chaotic' if mean_growth > 0 and positive_frac > 0.6 else 'Mixed or weakly chaotic' if mean_growth > -0.01 else 'Likely stable'}"
    )
    
    plt.figtext(0.5, 0.01, summary, ha='center', fontsize=12, 
              bbox=dict(facecolor='wheat', alpha=0.8))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    plt.savefig(file_out, bbox_inches='tight')
    
    if do_show:
        plt.show()
    
    plt.close()
    
    # Return key metrics
    return {
        'mean_growth_rate': mean_growth,
        'median_growth_rate': median_growth,
        'positive_growth_fraction': positive_frac,
        'chaos_onset': chaos_onset if 'chaos_onset' in locals() else None,
        'window_centers': window_centers,
        'growth_rates': growth_rates
    }

def plot_divergence_ratios(all_signals, all_labels, file_out, reference_idx=None,
                          n_taps=1, do_show=False):
    """
    Plot the relative rates of divergence between consecutive time steps.
    A complementary method that doesn't require exponential fitting.
    
    Parameters:
    -----------
    all_signals : list
        List of (nsteps, 1) numpy arrays containing signal values
    all_labels : list
        List of strings identifying each signal
    file_out : str
        Path where to save the resulting plot
    reference_idx : int, optional
        Index of the reference/observed signal (default: None)
    n_taps : int, optional
        Number of taps for the low pass filter (default: 1)
    do_show : bool, optional
        Whether to display the plot (default: False)
    """
    # Apply low pass filter to all signals if n_taps > 1
    
    filtered_signals = [apply_low_pass_filter(signal, n_taps) for signal in all_signals]
    
    # Determine which signals to include
    if reference_idx is not None:
        algorithm_indices = [i for i in range(len(filtered_signals)) if i != reference_idx]
        algorithm_signals = [filtered_signals[i] for i in algorithm_indices]
        algorithm_labels = [all_labels[i] for i in algorithm_indices]
    else:
        algorithm_signals = filtered_signals
        algorithm_labels = all_labels
    
    # Calculate pairwise differences between all algorithms
    n_algorithms = len(algorithm_signals)
    
    if n_algorithms < 2:
        print("Need at least 2 algorithms to compute divergence ratios")
        return None
    
    # Calculate pairwise absolute differences at each time step
    pair_diffs = []
    pair_labels = []
    
    for i in range(n_algorithms):
        for j in range(i+1, n_algorithms):
            diff = np.abs(algorithm_signals[i] - algorithm_signals[j])
            pair_diffs.append(diff)
            pair_labels.append(f"{algorithm_labels[i]} vs {algorithm_labels[j]}")
    
    # Calculate average pairwise difference at each time step
    avg_diff = np.mean(pair_diffs, axis=0)
    
    # Calculate ratio of consecutive differences (divergence rate)
    diverg_ratios = np.zeros(len(avg_diff)-1)
    for i in range(1, len(avg_diff)):
        # if avg_diff[i-1] > 1e-10:  # Avoid division by zero
        #     diverg_ratios[i-1] = avg_diff[i] / avg_diff[i-1]
        # else:
        #     diverg_ratios[i-1] = 1.0  # Default to no change when previous value is too small
        diverg_ratios[i-1] = avg_diff[i] / (avg_diff[i-1] + 1e-10)
    
    # Create the plot
    fig, axs = plt.subplots(2, 1, figsize=(12, 10))
    
    # Plot average difference
    axs[0].plot(avg_diff, 'b-', label='Average pairwise difference')
    axs[0].set_xlabel('Time Steps')
    axs[0].set_ylabel('Average Difference')
    axs[0].set_title('Average Pairwise Difference Between Algorithms')
    axs[0].grid(True)
    axs[0].legend()
    
    # Plot divergence ratios
    axs[1].plot(range(1, len(diverg_ratios)+1), diverg_ratios, 'r-')
    axs[1].axhline(y=1.0, color='k', linestyle='--', alpha=0.5, 
                  label='Ratio=1 (no acceleration in divergence)')
    
    # Highlight regions where ratio > 1 (accelerating divergence, potentially chaotic)
    for i in range(len(diverg_ratios)):
        if diverg_ratios[i] > 1.0:
            axs[1].axvspan(i+1, i+2, alpha=0.2, color='red')
    
    # Calculate key statistics
    mean_ratio = np.mean(diverg_ratios)
    median_ratio = np.median(diverg_ratios)
    accelerating_frac = np.sum(diverg_ratios > 1.0) / len(diverg_ratios)
    
    # Find potential onset of sustained chaotic behavior
    # (where we have several consecutive values > 1)
    window_size = min(10, len(diverg_ratios) // 5)
    if window_size > 1:
        rolling_mean = np.convolve(diverg_ratios, np.ones(window_size)/window_size, mode='valid')
        chaos_onset_candidates = np.where(rolling_mean > 1.05)[0]
        
        if len(chaos_onset_candidates) > 0:
            chaos_onset = chaos_onset_candidates[0] + window_size // 2
            axs[1].axvline(x=chaos_onset, color='g', linestyle='-', alpha=0.7,
                         label=f'Potential chaos onset at step {chaos_onset}')
    
    axs[1].set_xlabel('Time Steps')
    axs[1].set_ylabel('Divergence Ratio (t/t-1)')
    axs[1].set_title('Divergence Acceleration Ratio (>1: Accelerating Divergence)')
    axs[1].grid(True)
    axs[1].legend()
    
    # Add summary text
    summary = (
        f"Mean divergence ratio: {mean_ratio:.4f} (>1: Accelerating divergence, potential chaos)\n"
        f"Median divergence ratio: {median_ratio:.4f}\n"
        f"Fraction with accelerating divergence: {accelerating_frac:.2f}\n"
        f"System characterization: {'Likely chaotic' if mean_ratio > 1.05 and accelerating_frac > 0.6 else 'Mixed or weakly chaotic' if mean_ratio > 0.98 else 'Likely stable'}"
    )
    
    plt.figtext(0.5, 0.01, summary, ha='center', fontsize=12, 
              bbox=dict(facecolor='wheat', alpha=0.8))
    
    plt.tight_layout(rect=[0, 0.05, 1, 0.98])
    plt.savefig(file_out, bbox_inches='tight')
    
    if do_show:
        plt.show()
    
    plt.close()
    
    # Return key metrics
    return {
        'mean_divergence_ratio': mean_ratio,
        'median_divergence_ratio': median_ratio,
        'accelerating_fraction': accelerating_frac,
        'chaos_onset': chaos_onset if 'chaos_onset' in locals() else None
    }