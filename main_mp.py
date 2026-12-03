import os
import numpy as np
import tensorflow as tf

def setup_deterministic_environment(force_cpu):
    import os
    import numpy as np
    import tensorflow as tf
    
    # Basic environment settings
    os.environ['PYTHONHASHSEED'] = '0'
    if force_cpu:
        os.environ["CUDA_VISIBLE_DEVICES"] = "-1"  # Force CPU
    
    # Force deterministic operations
    os.environ['TF_DETERMINISTIC_OPS'] = '1'
    os.environ['TF_USE_CUDNN_DETERMINISTIC'] = '1'
    os.environ['TF_DISABLE_SEGMENT_REDUCTION_OP_DETERMINISM_EXCEPTIONS'] = 'True'
    
    # Thread control
    os.environ['OMP_NUM_THREADS'] = '1'
    os.environ['OPENBLAS_NUM_THREADS'] = '1'
    os.environ['MKL_NUM_THREADS'] = '1'
    os.environ['VECLIB_MAXIMUM_THREADS'] = '1'
    os.environ['NUMEXPR_NUM_THREADS'] = '1'
    
    # TF specific settings
    tf.config.threading.set_inter_op_parallelism_threads(1)
    tf.config.threading.set_intra_op_parallelism_threads(1)
    #tf.config.experimental.enable_op_determinism() # Doesn't work with the env 'prediction' tmp pao
    
    # Set random seeds
    np.random.seed(0)
    tf.random.set_seed(0)
    #tf.keras.utils.set_random_seed(0) # Doesn't work with the env 'prediction' tmp pao
    
    # Disable mixed precision
    tf.keras.mixed_precision.set_global_policy('float32')
    
    # Force synchronous execution
    tf.config.experimental.set_synchronous_execution(True)




from VMD_pers import VMD_pers
from ncvmd import NCVMD
from mvmd import MVMD
from sklearn.preprocessing import MinMaxScaler
import argparse
from data_setup import load_data
from scipy.stats import norm
from forecasting import do_multi_forecasting
from data_setup import create_sequences, split_data_multitest
from plot_results import plot_graphs, plot_losses, plot_RMSEs, plot_N_graphs, plot_cumulative_RMSEs, plot_granger, plot_freq_weights, compute_n_plot_spectrum, plot_dots_and_subsets, plot_dots, plot_main_graphs, plot_final_weights, plot_weights_evolution, plot_graph_differences, plot_variance_and_chaos_analysis, analyze_predictability_horizon, plot_local_growth_rates, plot_divergence_ratios

from latex_gen import generate_partition_table, generate_error_table
from granger_causality import granger_causality_stream_modes, compute_MSC
from utils import weighted_average_granger
import time
import concurrent.futures
from concurrent.futures import ThreadPoolExecutor, ProcessPoolExecutor

# ***************** FLAGS
hack_to_make_it_quick_for_debug = False
just_do_the_RMSE_graph = False

do_early_stopping = True
do_use_granger_weights = False

use_multiprocessing = False
force_CPU = True


setup_deterministic_environment(force_CPU)

def setup_mode_forecasting(
    method,
    i_stream,
    k_mode,
    mode_llst,
    mode_tr_llst,
    heuristic_tr_lllst,
    stream_modes,
    stream_modes_tr,
    do_use_granger_weights=False,
    raw_data=None,
    raw_data_tr=None
):
    """
    Sets up the configuration for N-1 or 1-1 Mode Forecasting based on the selected method.
    
    Parameters:
        method (string): The forecasting method ('VMD' for 1-1, all the other ones for N-1).
        i_stream (int): The current stream index.
        k_mode (int): The current mode index.
        mode_llst (list): List of input modes for forecasting.
        mode_tr_llst (list): List of training input modes.
        heuristic_tr_lllst (list): List of heuristic weights for training.
        stream_modes (array-like): Stream modes for 1-1 forecasting.
        stream_modes_tr (array-like): Training stream modes for 1-1 forecasting.
        do_use_granger_weights (bool): Whether to use Granger weights.
        raw_data (array-like): The original raw data (for NO_DECOMP method).
        raw_data_tr (array-like): The training raw data (for NO_DECOMP method).
    
    Returns:
        dict: A dictionary containing the forecasting configuration.
    """

    # NOTE config['stream_to_forecast'] must be always 0 for the way
    # multistep forecastng is performed

    config = {}

    if method == 'NO_DECOMP':
        # Direct forecasting without decomposition
        config['input_modes'] = [raw_data[i_stream]]
        config['input_modes_tr'] = [raw_data_tr[i_stream]]
        config['num_in_streams'] = 1  # Single input (the original signal)
        config['stream_to_forecast'] = 0  # The only one
        config['num_out_streams'] = 1
        config['heuristic_weights'] = None
        config['heuristic_method'] = None
        config['init_weight_mode'] = None
    elif method in {'VMDWMS', 'VMDMS'}:
        # Perform modified N-1 Mode Forecasting
        config['input_modes'] = mode_llst[i_stream][k_mode][:, :]
        config['input_modes_tr'] = mode_tr_llst[i_stream][k_mode][:, :]
        config['num_in_streams'] = len(mode_tr_llst[i_stream][k_mode])
        config['stream_to_forecast'] = 0  # The first one
        config['num_out_streams'] = 1  # Switch here to multiple outputs

        if not do_use_granger_weights:
            # VMDMS
            config['heuristic_weights'] = None
            config['heuristic_method'] = None
            config['init_weight_mode'] = None
        else:
            # VMDWMS
            config['heuristic_weights'] = heuristic_tr_lllst[i_stream][k_mode]
            config['heuristic_method'] = 0
            config['init_weight_mode'] = 1  #  (1 -> all kernel gates initialized and preserved)
    
    elif method == 'VMD':
        # Perform 1-1 Mode Forecasting
        config['input_modes'] = [stream_modes[i_stream, k_mode, :]]
        config['input_modes_tr'] = [stream_modes_tr[i_stream, k_mode, :]]
        config['num_in_streams'] = 1
        config['num_out_streams'] = 1
        config['stream_to_forecast'] = 0  # The only one
        config['heuristic_weights'] = None
        config['heuristic_method'] = None
        config['init_weight_mode'] = None
    elif method == 'MVMD':
        config['input_modes'] = stream_modes[i_stream, :, k_mode, :]
        config['input_modes_tr'] = stream_modes_tr[i_stream, :, k_mode, :]
        config['num_in_streams'] = len(stream_modes[i_stream, :, k_mode, :])
        config['num_out_streams'] = 1
        config['stream_to_forecast'] = 0  # The only one
        config['heuristic_weights'] = None
        config['heuristic_method'] = None
        config['init_weight_mode'] = None
    elif method == 'NCVMD':
        config['input_modes'] = stream_modes[i_stream, :, k_mode, :]
        config['input_modes_tr'] = stream_modes_tr[i_stream, :, k_mode, :]
        config['num_in_streams'] = len(stream_modes[i_stream, :, k_mode, :])
        config['num_out_streams'] = 1
        config['stream_to_forecast'] = 0 
        config['heuristic_weights'] = None
        config['heuristic_method'] = None
        config['init_weight_mode'] = None

    return config

def make_n_plot_partitions(base_dir,file_spectrum, stream_modes, stream_modes_tr, stream_freqs_tr, stream_hatmodes_tr, thsh, latex_dir):

    bandwidth_tr_lst = compute_n_plot_spectrum(stream_hatmodes_tr, 
                                            stream_freqs_tr, file_spectrum, do_show = False)
    freqs_tr = [freq_tr for freqs_tr in stream_freqs_tr for freq_tr in freqs_tr] #np.squeeze(omegas.reshape(-1, 1))
    modes_tr = [mode_tr for modes_tr in stream_modes_tr for mode_tr in modes_tr]
    modes = [mode for modes in stream_modes for mode in modes]

    # index 0->streams 1->modes to forecast for each stream 2->stream modes to be used 
    # for forecasting each mode
    mode_llst = [] 
    mode_tr_llst = []
    freq_tr_llst = [] 
    freq_id_subsets_tr_llst = [] 
    for i_stream_tr, mode_freqs_tr in enumerate(stream_freqs_tr):
        freq_tr_lst, mode_tr_lst, mode_lst, freq_id_subsets_tr_lst = do_partition(i_stream_tr, mode_freqs_tr, freqs_tr, modes_tr, modes, thsh, bandwidth_tr_lst, latex_dir)
        mode_tr_llst.append(mode_tr_lst)
        mode_llst.append(mode_lst)
        freq_tr_llst.append(freq_tr_lst)
        freq_id_subsets_tr_llst.append(freq_id_subsets_tr_lst)
        file_subsets = f'{base_dir}/VMD_freq_subsets_{i_stream_tr}.png'
        plot_dots_and_subsets(stream_freqs_tr, freq_tr_lst, thsh/10, file_subsets, do_show = False)

    return mode_tr_llst, mode_llst, freq_tr_llst, freq_id_subsets_tr_llst




def do_partition(i_stream_tr, target_stream_freqs_tr, streams_freqs_tr, stream_modes_tr, stream_modes, thsh, bandwidth_lst, latex_dir):
    freq_subsets_tr = []
    freq_id_subsets_tr = [] 
    mode_subsets_tr = []
    mode_subsets = []

    for i in range(len(target_stream_freqs_tr)):
        # Initialize the subsets with the forecasting target elements: they should be the first element of each list
        # Because of the way the per-set forecasting is organized
        assert(streams_freqs_tr[i_stream_tr*len(target_stream_freqs_tr) + i] == target_stream_freqs_tr[i])
        freq_subset_tr = [streams_freqs_tr[i_stream_tr*len(target_stream_freqs_tr) + i]]
        freq_id_subset_tr = [i_stream_tr*len(target_stream_freqs_tr) + i] # This is only useful for documentation purposes
        mode_subset_tr = [stream_modes_tr[i_stream_tr*len(target_stream_freqs_tr) + i]]
        mode_subset = [stream_modes[i_stream_tr*len(target_stream_freqs_tr) + i]]

        for j in range(len(streams_freqs_tr)):
            if j != i_stream_tr*len(target_stream_freqs_tr) + i: # Don't want to include the same elements twice
                distance = np.linalg.norm(target_stream_freqs_tr[i] - streams_freqs_tr[j])

                if distance < thsh*bandwidth_lst[j]:
                    freq_subset_tr.append(np.array(streams_freqs_tr[j]))
                    freq_id_subset_tr.append(j)
                    mode_subset_tr.append(np.array(stream_modes_tr[j]))
                    mode_subset.append(np.array(stream_modes[j]))

        freq_subsets_tr.append(np.array(freq_subset_tr))
        freq_id_subsets_tr.append(np.array(freq_id_subset_tr))
        mode_subsets_tr.append(np.array(mode_subset_tr))
        mode_subsets.append(np.array(mode_subset))

    # generate a latex file
    with open(f'{latex_dir}/output_{i_stream_tr}.tex', 'w') as f:
        f.write(generate_partition_table(freq_id_subsets_tr, 4)) # This func is only useful for documentation purposes, so the number of streams (4) is hardcoded

    return freq_subsets_tr, mode_subsets_tr, mode_subsets, freq_id_subsets_tr


def forecast_task(i_method, method, i_stream, k, mode_llst, mode_tr_llst, stream_modes, stream_modes_tr, do_use_granger_weights, heuristic_tr_lllst, num_test_samples, num_tests, time_steps_in, forecasting_steps, increment_x, model_type, scaler, nums_epochs, do_early_stopping, ensemble_method, raw_data=None, raw_data_tr=None):
    setup_deterministic_environment(force_CPU)
    # Call the function with the required parameters
    forecasting_config = setup_mode_forecasting(
        method=method,
        i_stream=i_stream,
        k_mode=k,
        mode_llst=mode_llst,
        mode_tr_llst=mode_tr_llst,
        heuristic_tr_lllst=heuristic_tr_lllst,
        stream_modes=stream_modes,
        stream_modes_tr=stream_modes_tr,
        do_use_granger_weights=do_use_granger_weights,
        raw_data=raw_data,
        raw_data_tr=raw_data_tr
    )

    # Extract configuration values
    input_modes = forecasting_config['input_modes']
    input_modes_tr = forecasting_config['input_modes_tr']
    num_in_streams = forecasting_config['num_in_streams']
    num_out_streams = forecasting_config['num_out_streams']
    stream_to_forecast = forecasting_config['stream_to_forecast']
    heuristic_weights = forecasting_config['heuristic_weights']
    heuristic_method = forecasting_config['heuristic_method']
    init_weight_mode = forecasting_config['init_weight_mode']

    # For NO_DECOMP, always use the first time_steps_in value
    time_step = time_steps_in[0] if method == 'NO_DECOMP' else time_steps_in[k]

    list_models = []
    mode_result, testY_i, list_models, weight_history_callback = do_multi_forecasting(
                                                            (i_method, i_stream, k),
                                                            stream_to_forecast, 
                                                            input_modes, 
                                                            input_modes_tr, 
                                                            num_test_samples, 
                                                            num_tests, 
                                                            time_step, 
                                                            forecasting_steps, 
                                                            increment_x, 
                                                            model_type, 
                                                            scaler, 
                                                            num_in_streams, 
                                                            num_out_streams, 
                                                            nums_epochs, 
                                                            do_early_stopping, 
                                                            ensemble_method,
                                                            heuristic_weights,
                                                            heuristic_method, 
                                                            init_weight_mode)
    
    return mode_result, testY_i, list_models, weight_history_callback


# Debug

# omegas =  np.random.rand(12, 4)
# omegas_all = np.squeeze(omegas.reshape(-1, 1))
# thsh = .01
# subsets = do_partition(omegas[:,0], omegas_all, thsh)
# plot_dots_and_subsets(omegas, subsets, thsh, do_show = True)

# exit(1)

# SET UP GENERAL VARIABLES & DIRECTORIES ---------------------------------------------------------------------------------

start_time = time.time()

weight_history = None

# PARSING
parser = argparse.ArgumentParser()

# Add the arguments
parser.add_argument('--chosen_dataset', type=str, default='fincantieri')
parser.add_argument('--time_series_target', type=str, default='Acc. Substation Trafo #131,Acc. Substation Trafo #133,Acc. Substation Trafo #135,Acc. Substation Trafo #232')
parser.add_argument('--tau', type=float, default=0.0)
parser.add_argument('--init', type=int, default=1)
parser.add_argument('--epochs', type=int, default=30)
parser.add_argument(
    "--methods",
    type=str,
    default="VMD,MVMD,VMDMS,NCVMD",
    help="Comma-separated decomposition methods to run (e.g. VMD,MVMD,VMDMS,NCVMD).",
)

# Parse the arguments
args = parser.parse_args()

# CHOOSE DATASET
chosen_dataset = args.chosen_dataset #"fincantieri"#"IOWA"#"Test_1D"#"IHEPC"#
if chosen_dataset == "fincantieri":
    time_series_target = args.time_series_target.split(',')#'Acc. Substation Trafo #131']
    num_test_samples = 6*8 #
elif chosen_dataset == "IHEPC": 
    time_series_target = ['Global_active_power']
    num_test_samples = 60*24 # 24h
elif chosen_dataset == "Test_1D":
    time_series_target = [None]
    num_test_samples = 330
elif chosen_dataset == "IOWA":
    time_series_target = [1, 2, 3, 4]
    num_test_samples = 330
elif chosen_dataset == "Solar_Radiation_Torino":
    time_series_target = [1, 2, 3, 4]
    num_test_samples = 24
elif chosen_dataset == "Solar_Radiation_Reykjavik":
    time_series_target = [1, 2, 3, 4]
    num_test_samples = 24
elif chosen_dataset == "Solar_Radiation_Siracusa":
    time_series_target = [1, 2, 3, 4]
    num_test_samples = 24
elif chosen_dataset == "Artificial2D_1":
    time_series_target = ['one', 'two']#, 'three', 'four']
    num_test_samples = 48


# SET VARIABLES
ns = len(time_series_target)
num_tests = 3#9#
do_show = True
do_scale_data_0_1 = True
     
scaler = MinMaxScaler(feature_range=(-.6, .6)) 

# SET ANN HYPERPARAMETERS
model_type = "lstm"
ensemble_method = 1
increment_x = 1  
nums_epochs = args.epochs

time_steps_in = (150, 140, 130, 120, 100, 80, 60, 40, 30, 25, 20, 20) # Assume that the VMD creates modes for low to high frequencies
ann_forecasting_steps = 1

# VMD PARAMETERS
alpha = 2000       # moderate bandwidth constraint  
tau = args.tau #0#1#0#1.8#           # noise-tolerance (no strict fidelity enforcement)  
K = 12#6#4# len(peaks)     # K modes 
if hack_to_make_it_quick_for_debug:
    time_series_target = time_series_target[:2]
    nums_epochs = 3
    K = 2    
    ns = len(time_series_target)
omega0 = None
DC = 0             # no DC part imposed  
init = args.init#1           # 0: initialize omegas with 0; 1: initialize omegas uniformly; 2: initialize omegas randomly 3: use omega0  
tol = 1e-7  

# GRANGER Causality (in Freq. Domain)
fs = 1.0  # Sampling frequency
nperseg = 256  # Length of each segment for Welch's method

thsh_partition = .05 #.1 #

# Methods compared in Fazzini et al., Forecasting 2025 (NCD-Pred = NCVMD branch).
perform_forecasting = [m.strip() for m in args.methods.split(",") if m.strip()]
num_methods = len(perform_forecasting)

# ***************** PREPARE GENERAL RESULT FOLDERS
dir_plot_lst = []
#Dirdata = f'H{num_test_samples}_tau{tau}_{model_type}_ensemb{ensemble_method}_init{init}_ts{time_steps_in}_ep{nums_epochs}_es{int(do_early_stopping)}_scale{scaler.feature_range}_thshPartition{thsh_partition}_useGrWeights{int(do_use_granger_weights)}'
#Dirdata = f'H{num_test_samples}_tau{tau}_init{init}_ep{nums_epochs}_es{int(do_early_stopping)}_scale{scaler.feature_range}_thshPart{thsh_partition}_GrW{int(do_use_granger_weights)}'
Dirdata = f'H{num_test_samples}_tau{tau}_init{init}_ep{nums_epochs}_es{int(do_early_stopping)}_scale{scaler.feature_range}_thshPart{thsh_partition}_GrW{int(do_use_granger_weights)}_K{K}'
for target in time_series_target:
    dirs_plot = []
    for i_method in range(num_methods):
        if perform_forecasting[i_method] is not None:
            dirs_plot += [
                            f'Results/{chosen_dataset}/{Dirdata}/{target}/{perform_forecasting[i_method]}/Graphs', 
                            f'Results/{chosen_dataset}/{Dirdata}/{target}/{perform_forecasting[i_method]}/RMSEs', 
                            f'Results/{chosen_dataset}/{Dirdata}/{target}/{perform_forecasting[i_method]}/Stats',
                        ]
    dirs_plot += [f'Results/{chosen_dataset}/{Dirdata}/{target}/X_Res']
    for item in dirs_plot:
        os.makedirs(item, exist_ok=True)
    dir_plot_lst.append(dirs_plot)

base_plot_dir_elabs = f'Results/{chosen_dataset}/{Dirdata}/Elabs'
base_latex_dir = f'Latex/{chosen_dataset}/{Dirdata}'
os.makedirs(base_plot_dir_elabs, exist_ok=True)
os.makedirs(base_latex_dir, exist_ok=True)


if not just_do_the_RMSE_graph:

    # Initialize result dictionaries
    results_dict = {}
    tests_dict = {}

    df = load_data(chosen_dataset, time_series_target)

    if chosen_dataset == "IHEPC":
        crop = 10000
        df = df[-crop:]



    data = np.array(df.values.T)



    # The following is needed because VMD wants even sized signals: 
    # in case of "oddity", keep the most recent data
    data = data[:, -(data.shape[1]//2)*2:]

    # This hack is necessary to generate the proper plots for the article:
    val_extra_normalization_for_latex = np.max(data[:2, -144:])


    frequencies_set = []
    granger_coefficients = []
    for i in range(len(data)):
        # the following 'j' loop generates redundant data, but easier to retrieve
        for j in range(len(data)):
            x_ = data[i][:-num_tests*num_test_samples]
            y_ = data[j][:-num_tests*num_test_samples]
            frequencies, granger_coefficient = compute_MSC(x_, y_, fs, nperseg)
            frequencies_set.append(frequencies)
            granger_coefficients.append(granger_coefficient)


    granger_dict_lst = []
    for item_freq, item_granger in zip(frequencies_set, granger_coefficients): 
        granger_dict_lst.append(dict(zip(item_freq, item_granger)))

    # Plotting the results
    if not hack_to_make_it_quick_for_debug and do_use_granger_weights:
        plot_granger(len(data), granger_dict_lst)



    # ***************** Perform Decomposition

    b_decomposition_performed = False
    stream_modes_dict = {}
    stream_hatmodes_dict = {}
    stream_freqs_dict = {}
    stream_modes_tr_dict = {}
    stream_hatmodes_tr_dict = {}
    stream_freqs_tr_dict = {}
    
    # Create raw data dictionary for NO_DECOMP
    raw_data_dict = {}
    raw_data_tr_dict = {}
    
    for algorithm in perform_forecasting:
        if algorithm == 'NO_DECOMP':
            # Store the raw data for direct forecasting
            raw_data_dict[algorithm] = data
            raw_data_tr_dict[algorithm] = data[:, :-num_tests*num_test_samples]
            
            # Create placeholder dictionaries to maintain consistency with other methods
            # These won't be used for forecasting but help keep the code structure
            stream_modes_dict[algorithm] = np.zeros((len(data), 1, data.shape[1]))  # Just one "mode" which is the signal itself
            stream_hatmodes_dict[algorithm] = np.zeros((len(data), 1, data.shape[1]))  # Placeholder
            stream_freqs_dict[algorithm] = np.zeros((len(data), 1))  # Placeholder
            stream_modes_tr_dict[algorithm] = np.zeros((len(data), 1, data[:, :-num_tests*num_test_samples].shape[1]))
            stream_hatmodes_tr_dict[algorithm] = np.zeros((len(data), 1, data[:, :-num_tests*num_test_samples].shape[1]))
            stream_freqs_tr_dict[algorithm] = np.zeros((len(data), 1))  # Placeholder
            
            print(f"Done storing raw data for NO_DECOMP")
        elif algorithm in ('VMD', 'VMDMS', 'VMDWMS'):
            if b_decomposition_performed == False:
                b_decomposition_performed = True
                # Define the following as lists as apparently "append" is more optimized for lists...
                stream_modes = []
                stream_hatmodes = []
                stream_freqs = []
                stream_modes_tr = []
                stream_hatmodes_tr = []
                stream_freqs_tr = []
                for i, item in enumerate(data):
                    u, u_hat, omega = VMD_pers(item, alpha, tau, K, DC, init, tol, omega0)
                    u_tr, u_hat_tr, omega_tr = VMD_pers(item[:-num_tests*num_test_samples], 
                                                        alpha, tau, K, DC, init, tol, omega0)

                    stream_modes.append(u)
                    stream_hatmodes.append(u_hat.T) # For some reason u_hat has transposed shape w.r.t u.
                    stream_freqs.append(omega[-1])
                    stream_modes_tr.append(u_tr)
                    stream_hatmodes_tr.append(u_hat_tr.T)
                    stream_freqs_tr.append(omega_tr[-1])
                    print(f"Done VMD of item {i+1} of {len(data)}")

                # ...Now convert lists to arrays
                stream_modes_ = np.array(stream_modes)
                stream_hatmodes_ = np.array(stream_hatmodes)
                stream_freqs_ = np.array(stream_freqs)
                stream_modes_tr_ = np.array(stream_modes_tr)
                stream_hatmodes_tr_ = np.array(stream_hatmodes_tr)
                stream_freqs_tr_ = np.array(stream_freqs_tr)

                # Stick into the dict
                stream_modes_dict[algorithm] = stream_modes_    
                stream_hatmodes_dict[algorithm] = stream_hatmodes_  
                stream_freqs_dict[algorithm] = stream_freqs_  
                stream_modes_tr_dict[algorithm] = stream_modes_tr_  
                stream_hatmodes_tr_dict[algorithm] = stream_hatmodes_tr_  
                stream_freqs_tr_dict[algorithm] = stream_freqs_tr_
            else: 
                for processed_alg in ('VMD', 'VMDMS', 'VMDWMS'):
                    if stream_modes_dict.get(processed_alg) is not None:
                        # Found a previously processed algorithm, use its results
                        stream_modes_dict[algorithm] = stream_modes_dict[processed_alg]
                        stream_hatmodes_dict[algorithm] = stream_hatmodes_dict[processed_alg]
                        stream_freqs_dict[algorithm] = stream_freqs_dict[processed_alg]
                        stream_modes_tr_dict[algorithm] = stream_modes_tr_dict[processed_alg]
                        stream_hatmodes_tr_dict[algorithm] = stream_hatmodes_tr_dict[processed_alg]
                        stream_freqs_tr_dict[algorithm] = stream_freqs_tr_dict[processed_alg]
                        break  
        elif algorithm == 'NCVMD':
            # Define the following as lists (following the same pattern as VMD section)
            stream_modes = []
            stream_hatmodes = []
            stream_freqs = []
            stream_modes_tr = []
            stream_hatmodes_tr = []
            stream_freqs_tr = []
            
            # for the way the method is implemented in NCVMD, 0 always goes first
            beta = (0, 1200, 1200, 1200) # beta = (0, 8000, 8000, 8000) # Thesis Setting, along with tau = 0 for NCVMD only #
            Niter = 500
            
            for id_main_channel in range(len(data)):
                u_ncvmd, u_hat_ncvmd, omega_ncvmd = NCVMD(data, K, id_main_channel, tau, beta, Niter)       
                u_ncvmd_tr, u_hat_ncvmd_tr, omega_ncvmd_tr = NCVMD(data[:, :-num_tests*num_test_samples], 
                                                                    K, id_main_channel, tau, beta, Niter)       
                
                # Append results for this stream
                stream_modes.append(u_ncvmd)
                stream_hatmodes.append([el.T for el in u_hat_ncvmd])
                stream_freqs.append([el[-1] for el in omega_ncvmd])
                stream_modes_tr.append(u_ncvmd_tr)
                stream_hatmodes_tr.append([el.T for el in u_hat_ncvmd_tr])
                stream_freqs_tr.append([el[-1] for el in omega_ncvmd_tr])
                
                print(f"Done NCVMD for stream {id_main_channel + 1} of {len(data)}")
            
            # Convert lists to arrays (following the pattern used in VMD section)
            stream_modes_dict[algorithm] = np.array(stream_modes)
            stream_hatmodes_dict[algorithm] = np.array(stream_hatmodes)
            stream_freqs_dict[algorithm] = np.array(stream_freqs)
            stream_modes_tr_dict[algorithm] = np.array(stream_modes_tr)
            stream_hatmodes_tr_dict[algorithm] = np.array(stream_hatmodes_tr)
            stream_freqs_tr_dict[algorithm] = np.array(stream_freqs_tr)
            
        elif algorithm == 'MVMD':
            # Define the following as lists (following the same pattern as VMD section)
            stream_modes = []
            stream_hatmodes = []
            stream_freqs = []
            stream_modes_tr = []
            stream_hatmodes_tr = []
            stream_freqs_tr = []
            
            Niter = 500
            
            u_mvmd, u_hat_mvmd, omega_mvmd = MVMD(data, alpha, tau, K, DC, init, tol, None, Niter)
            u_mvmd_tr, u_hat_mvmd_tr, omega_mvmd_tr = MVMD(data[:, :-num_tests*num_test_samples], 
                                                    alpha, tau, K, DC, init, tol, None, Niter)
                
            for id_main_channel in range(len(data)):
                # Transpose the arrays
                transposed_u_mvmd = np.transpose(u_mvmd, (2, 0, 1)).copy()
                transposed_u_hat_mvmd = np.transpose(u_hat_mvmd, (2, 0, 1)).copy()
                transposed_u_mvmd_tr = np.transpose(u_mvmd_tr, (2, 0, 1)).copy()
                transposed_u_hat_mvmd_tr = np.transpose(u_hat_mvmd_tr, (2, 0, 1)).copy()
                
                # Swap index id_main_channel with index 0 in the first dimension
                if id_main_channel != 0:  # Only swap if they're different indices
                    temp = transposed_u_mvmd[0].copy()
                    transposed_u_mvmd[0] = transposed_u_mvmd[id_main_channel].copy()
                    transposed_u_mvmd[id_main_channel] = temp
                    
                    temp = transposed_u_hat_mvmd[0].copy()
                    transposed_u_hat_mvmd[0] = transposed_u_hat_mvmd[id_main_channel].copy()
                    transposed_u_hat_mvmd[id_main_channel] = temp
                    
                    temp = transposed_u_mvmd_tr[0].copy()
                    transposed_u_mvmd_tr[0] = transposed_u_mvmd_tr[id_main_channel].copy()
                    transposed_u_mvmd_tr[id_main_channel] = temp
                    
                    temp = transposed_u_hat_mvmd_tr[0].copy()
                    transposed_u_hat_mvmd_tr[0] = transposed_u_hat_mvmd_tr[id_main_channel].copy()
                    transposed_u_hat_mvmd_tr[id_main_channel] = temp
                
                # Append results for this stream
                stream_modes.append(transposed_u_mvmd)
                stream_hatmodes.append(transposed_u_hat_mvmd)
                stream_freqs.append(omega_mvmd[-1])
                stream_modes_tr.append(transposed_u_mvmd_tr)
                stream_hatmodes_tr.append(transposed_u_hat_mvmd_tr)
                stream_freqs_tr.append(omega_mvmd_tr[-1])                
            
            # Convert lists to arrays (following the pattern used in VMD section)
            stream_modes_dict[algorithm] = np.array(stream_modes)
            stream_hatmodes_dict[algorithm] = np.array(stream_hatmodes)
            stream_freqs_dict[algorithm] = np.array(stream_freqs)
            stream_modes_tr_dict[algorithm] = np.array(stream_modes_tr)
            stream_hatmodes_tr_dict[algorithm] = np.array(stream_hatmodes_tr)
            stream_freqs_tr_dict[algorithm] = np.array(stream_freqs_tr)

            print(f"Done MVMD")
    
    # ***************** SUMMARY ON INPUT DATA
    # INPUTS:
    # stream_modes (3D), array where each element is a stream array of mode arrays from the original data arrays.
    # stream_modes_tr (3D), array where each element is a stream array of mode arrays from the train data arrays.
    # mode_llst (4D), list where each element is a stream list of mode lists of partitioned (variably-sized) stream arrays from the original data arrays.
    # mode_tr_llst (4D), list where each element is a stream list of mode lists of partitioned (variably-sized) stream arrays from the train data arrays.
    # freq_tr_llst(4D), per-stream list of per-mode lists of variably-sized arrays containing the central frequencies
    # The latest two list based structures have been used because np.array() expects sequences 
    # of the same length when creating a multi-dimensional array 
    # for instance np.array(np.array([1]), np.array([2,4])) throws an error.
    # Another option could be fill the missing arrays in original and train data with arrays of 'None' with the relative length.
    # That would allow to make an array of arrays (of arrays...) instead of a list of lists (of arrays...)
    # So, about stream_modes (or stream_modes_tr):
    # It is a 3D array: 
    # - stream_modes an array of length 'num_of_streams_in_the_dataset' and corresponds to the streams to forecast 
    # - stream_modes[0] is an array of length 'num_of_modes' each stream is decomposed into    
    # - stream_modes[0][0] is an array of length 'num_time_steps'   
     
    # About stream_modes (or mode_tr_llst):
    # It is a 4D array: 
    # - mode_tr_llst is list of length 'num_of_streams_in_the_dataset' and corresponds to the streams to forecast 
    # - mode_tr_llst[0] is a list of length 'num_of_modes' each stream is decomposed into    
    # - mode_tr_llst[0][0] is a 2D array of length 'num_of_modes_chosen_by_the_partition_procedure'x'num_time_steps'. Each row has at least one 1D array (the stream to forecast) and has up to the number of the streams in the dataset ('num_of_streams_in_the_dataset')     
    # - mode_tr_llst[0][0][0] is an 1D array of length 'num_time_steps'       

    # The following computes Granger Causality in time domain for each mode
    #granger_causality_stream_modes(stream_modes)



    # NOTE: The chaotic behavior of recursion can be addressed in various ways:

    # N (N-1) networks, recursion for T time steps of the forecasting signal.
    # N (N-1) networks, recursion for T time steps of all signals.
    # Fully connected (N-N) network, recursion for T time steps of all signals.
    # N/M fully connected (N-M) networks, 1 < M < N, recursion for T time steps of the forecasting signal.
    # N/M fully connected (N-M) networks, 1 < M < N, recursion for T time steps of all signals.
    # (N-k) networks, where k is the number of time steps, recursion for T/k time steps of the forecasting signal.
    # (N-k) networks, where k is the number of time steps, recursion for T/k time steps of all signals.
    # Mixed solutions with ANN with k > 1 outputs and the other machineries.    

    
    # Initialize result dictionaries - each method will have a dict entry
    results_dict = {}
    tests_dict = {}
    
    id_dir = 0
    num_type_graphs = 3
    for i_method in range(num_methods):
        method_name = perform_forecasting[i_method]
        results_dict[method_name] = {}
        
        if method_name in ('VMDMS', 'VMDWMS'):
            # ***************** MAKE AND PLOT PARTITIONS

            file_spectrum = f'{base_plot_dir_elabs}/VMD_spectrum_{method_name}.png'

            mode_tr_llst, mode_llst, freq_tr_llst, freq_id_subsets_tr_llst = make_n_plot_partitions(base_plot_dir_elabs, file_spectrum, stream_modes_dict[method_name], stream_modes_tr_dict[method_name], stream_freqs_tr_dict[method_name], stream_hatmodes_tr_dict[method_name], thsh_partition, base_latex_dir)

            # Fill in the heuristic list
            # Initialize heuristic_tr_lllst with the same structure as freq_tr_llst
            if do_use_granger_weights:
                heuristic_tr_lllst = [[[] for _ in range(K)] for _ in range(len(data))]

                # Iterate over each stream
                for stream_index in range(len(data)):
                    for mode_index in range(K):
                        for freq_index, central_frequency in enumerate(freq_tr_llst[stream_index][mode_index]):
                            # Identify the stream from freq_id_subsets_tr_llst
                            other_stream_id = (freq_id_subsets_tr_llst[stream_index][mode_index][freq_index] // K)
                            
                            # Determine the dictionary index
                            dict_id = stream_index * len(data) + other_stream_id
                            
                            granger_dict = granger_dict_lst[dict_id]

                            # Interpolate the frequency using the weighted_average_granger function
                            interpolated_value = weighted_average_granger(granger_dict, central_frequency)

                            # Append the interpolated value to heuristic_tr_lllst
                            heuristic_tr_lllst[stream_index][mode_index].append(interpolated_value)


                # Plot Frequency Weight Graph
                #
                file_freq_weights = f'{base_plot_dir_elabs}/VMD_freq_weights_{method_name}.png'
                plot_freq_weights(file_freq_weights, granger_dict_lst, freq_tr_llst, heuristic_tr_lllst, freq_id_subsets_tr_llst, len(freq_tr_llst))

            else:
                heuristic_tr_lllst = None
        else:
            heuristic_tr_lllst = None
            mode_tr_llst = None
            mode_llst = None
            freq_tr_llst = None
            freq_id_subsets_tr_llst = None
        
        for i_stream in range(len(data)):
            stream_name = time_series_target[i_stream]
            results_dict[method_name][stream_name] = {}
            
            # For NO_DECOMP, we only need to forecast once, not K times
            if method_name == 'NO_DECOMP':
                k_range = [0]  # Just one forecast
            else:
                k_range = range(K)  # K forecasts for each mode
                
            mode_results = []
            testY_ = []
            
            if method_name != 'NAIVE_PERSISTENCE' and method_name != 'NAIVE_SEASONAL':
                if use_multiprocessing:
                    with ThreadPoolExecutor(max_workers=os.cpu_count()) as executor:
                        # Create a list to store futures
                        futures = []
                        
                        # Submit tasks with explicit task_id
                        for k in k_range:
                            future = executor.submit(
                                forecast_task, 
                                i_method, method_name, i_stream, k, mode_llst, mode_tr_llst, 
                                stream_modes_dict[method_name], stream_modes_tr_dict[method_name], do_use_granger_weights, 
                                heuristic_tr_lllst, num_test_samples, num_tests, 
                                time_steps_in, ann_forecasting_steps, increment_x, 
                                model_type, scaler, nums_epochs, do_early_stopping, 
                                ensemble_method, raw_data_dict.get(method_name), raw_data_tr_dict.get(method_name)
                            )
                            futures.append(future)
                        
                        # Process results in order of completion                        
                        for future in concurrent.futures.as_completed(futures):
                            try:
                                mode_result, testY_i, list_models, weight_history_callback = future.result()
                                mode_results.append(mode_result)
                                testY_.append(testY_i)
                                if weight_history_callback is not None:
                                    weight_history = weight_history_callback
                                del mode_result, testY_i
                            except Exception as e:
                                print(f"Task failed with error: {e}")


                    for dir_plot in dir_plot_lst[i_stream]:
                        if not os.path.exists(dir_plot):
                            os.makedirs(dir_plot)

                    for k in range(len(k_range)):
                        plot_main_graphs(
                            k,
                            do_scale_data_0_1=do_scale_data_0_1,
                            num_tests=num_tests,
                            models=list_models,
                            target_graph=testY_[k],
                            ensemble=mode_results[k],
                            label_ensemble=model_type,
                            dir_base_1=dir_plot_lst[i_stream][id_dir],
                            dir_base_2=dir_plot_lst[i_stream][id_dir + 1],
                            dir_base_3=dir_plot_lst[i_stream][id_dir + 2]
                        )

                else:
                    for k in k_range:
                        # Call the function with the required parameters
                        forecasting_config = setup_mode_forecasting(
                            method=method_name,
                            i_stream=i_stream,
                            k_mode=k,
                            mode_llst=mode_llst,
                            mode_tr_llst=mode_tr_llst,
                            heuristic_tr_lllst=heuristic_tr_lllst,
                            stream_modes=stream_modes_dict[method_name],
                            stream_modes_tr=stream_modes_tr_dict[method_name],
                            do_use_granger_weights=do_use_granger_weights,
                            raw_data=raw_data_dict.get(method_name),
                            raw_data_tr=raw_data_tr_dict.get(method_name)
                        )

                        # Extract configuration values
                        input_modes = forecasting_config['input_modes']
                        input_modes_tr = forecasting_config['input_modes_tr']
                        num_in_streams = forecasting_config['num_in_streams']
                        num_out_streams = forecasting_config['num_out_streams']
                        stream_to_forecast = forecasting_config['stream_to_forecast']
                        heuristic_weights = forecasting_config['heuristic_weights']
                        heuristic_method = forecasting_config['heuristic_method']
                        init_weight_mode = forecasting_config['init_weight_mode']

                        # For NO_DECOMP, always use the first time_steps_in value
                        time_step = time_steps_in[0] if method_name == 'NO_DECOMP' else time_steps_in[k]

                        list_models = []
                        mode_result, testY_i, list_models, weight_history_callback = do_multi_forecasting(
                                                                                    (i_method, i_stream, k),
                                                                                    stream_to_forecast, 
                                                                                    input_modes, 
                                                                                    input_modes_tr, 
                                                                                    num_test_samples, 
                                                                                    num_tests, 
                                                                                    time_step, 
                                                                                    ann_forecasting_steps, 
                                                                                    increment_x, 
                                                                                    model_type, 
                                                                                    scaler, 
                                                                                    num_in_streams, 
                                                                                    num_out_streams, 
                                                                                    nums_epochs, 
                                                                                    do_early_stopping, 
                                                                                    ensemble_method,
                                                                                    heuristic_weights,
                                                                                    heuristic_method, 
                                                                                    init_weight_mode)
                        if weight_history_callback is not None:
                            weight_history = weight_history_callback
                        mode_results.append(mode_result) # (modes, tests, forecast, neuron index)
                        testY_.append(testY_i)
                        
                        for dir_plot in dir_plot_lst[i_stream]:
                            if not os.path.exists(dir_plot):
                                os.makedirs(dir_plot)

                        plot_main_graphs(
                            k,
                            do_scale_data_0_1=do_scale_data_0_1,
                            num_tests=num_tests,
                            models=list_models,
                            target_graph=testY_i,
                            ensemble=mode_result,
                            label_ensemble=model_type,
                            dir_base_1=dir_plot_lst[i_stream][id_dir],
                            dir_base_2=dir_plot_lst[i_stream][id_dir + 1],
                            dir_base_3=dir_plot_lst[i_stream][id_dir + 2]
                            )
        
            # Sum up the forecasts to get the forecast for the original signal
            # For NO_DECOMP, there's only one result, so no need to sum
            if method_name == 'NO_DECOMP':
                # For NO_DECOMP, we don't need to sum as there's only one mode
                forecast_signals = np.array([modes[:,0] for modes in mode_results[0]])
            elif method_name == "NAIVE_PERSISTENCE":
                forecast_signals = [data[i_stream][-(num_tests - i_test + 1) * num_test_samples:-(num_tests - i_test) * num_test_samples] for i_test in range(num_tests)]
            elif method_name == "NAIVE_SEASONAL":
                seasonality = 3 # Corresponding to 24h
                forecast_signals = [data[i_stream][-(num_tests - i_test + seasonality) * num_test_samples:-(num_tests - i_test + seasonality - 1) * num_test_samples] for i_test in range(num_tests)]
            else:
                # For decomposition methods, we need to sum all modes
                mode_results = [[modes[:,0] for modes in tests] for tests in mode_results]
                forecast_signals = np.sum(np.array(mode_results), axis=0)
                
            # # Plot Comparative Results: needs to create test data for the whole signal
            # In the following, any number of steps will do as we are only interested
            # in the test set. Chosen 0.
            _, dataY = create_sequences(np.expand_dims(data[i_stream], 1), time_steps_in[0], ann_forecasting_steps, increment_x)
            _, testsY = split_data_multitest(dataY, num_tests, num_test_samples)

            # Store test data only once per stream
            if stream_name not in tests_dict:
                tests_dict[stream_name] = {}

            for j in range(num_tests):
                test_id = f"test_{j}"
                
                # Store the forecast and test results in dictionaries
                results_dict[method_name][stream_name][test_id] = forecast_signals[j]
                
                # Store test data only once per test
                if test_id not in tests_dict[stream_name]:
                    tests_dict[stream_name][test_id] = testsY[j][:,0]
                
                graphs = [forecast_signals[j], testsY[j][:,0]]
                labels = [method_name, 'Target']
                plot_N_graphs(j, graphs, labels, dir_plot_lst[i_stream][id_dir], model_type, do_scale_data_0_1, 'test', val_extra_normalization_for_latex, do_show=False)

        # Increase the dir id to pick the right directories            
        id_dir += num_type_graphs
    
    # Save both the new dictionary format and the old array format for backward compatibility
    np.savez(f'Results/{chosen_dataset}/{Dirdata}/arrays_dict.npz', 
             results_dict=results_dict, 
             tests_dict=tests_dict)
    

# Load Data
# data_load = np.load(f'Results/{chosen_dataset}/{Dirdata}/arrays_dict.npz', allow_pickle=True)
# results_dict = data_load['results_dict'].item()
# tests_dict = data_load['tests_dict'].item()
# print("Loaded results from dictionary format")
try:
    data_load = np.load(f'Results/{chosen_dataset}/{Dirdata}/arrays_dict.npz', allow_pickle=True)
    results_dict = data_load['results_dict'].item()
    tests_dict = data_load['tests_dict'].item()
    print("Loaded results from dictionary format")
except FileNotFoundError:
    # Fall back to the old format
    print("Dictionary format not found, loading legacy array format...")
    data_load = np.load(f'Results/{chosen_dataset}/{Dirdata}/arrays.npz')
    loaded_results = data_load['results']
    loaded_tests = data_load['tests']
    
    # Convert old format to dictionary format
    results_dict = {}
    tests_dict = {}
    
    for i_method, method_name in enumerate(perform_forecasting):
        results_dict[method_name] = {}
        
        for i_stream, stream_name in enumerate(time_series_target):
            results_dict[method_name][stream_name] = {}
            
            if i_method == 0 and stream_name not in tests_dict:
                tests_dict[stream_name] = {}
            
            for j in range(num_tests):
                test_id = f"test_{j}"
                # Convert from flat array to dictionary structure
                idx = i_method*ns*num_tests + i_stream*num_tests + j
                results_dict[method_name][stream_name][test_id] = loaded_results[idx]
                
                if i_method == 0:
                    tests_dict[stream_name][test_id] = loaded_tests[j+i_stream*num_tests]

labels = list(perform_forecasting)

# Initialize an empty list to store all error values
all_rmse_values = []
all_mae_values = []
all_smape_values = []

for i_stream, target in enumerate(time_series_target):
    for j in range(num_tests):
        test_id = f"test_{j}"
        
        # Plot Signals' Graphs
        signals = []
        for method_name in perform_forecasting:
            # Get forecast result from dictionary
            forecast = results_dict[method_name][target][test_id]
            signals.append(np.squeeze(forecast).reshape(-1,1))
        
        # Get ground truth from tests dictionary
        observation = [np.squeeze(tests_dict[target][test_id]).reshape(-1,1)]

        # Crop Data
        #signals = [s[:len(signals[0])>>2] for s in signals]
        #observation = [observation[0][:len(observation[0])>>2]]

        all_signals = signals + observation
        all_labels = labels+["Target"]
        plot_N_graphs(
                        0, 
                        all_signals, 
                        all_labels, 
                        f'Results/{chosen_dataset}/{Dirdata}/{target}/X_Res',
                        f'graph_stream_{i_stream}_{j}', 
                        do_scale_data_0_1 = True, 
                        type_graph = 'test'
                        )
        
        # Plot Signals' RMSE Histograms
        file_out = f"Results/{chosen_dataset}/{Dirdata}/{target}/X_Res/RMSE_stream_{i_stream}_test_{j}"
        rmse_values, mae_values, smape_values, _, _ = plot_cumulative_RMSEs(
                                    signals, 
                                    observation,
                                    labels,
                                    file_out,
                                    )
        
        all_rmse_values.append(rmse_values)
        all_mae_values.append(mae_values)
        all_smape_values.append(smape_values)

        # # Compute Differences
        # dir_diff_out = f"Results/{chosen_dataset}/{Dirdata}/{target}/X_Res"
        # file_diff_out1 = f"{dir_diff_out}/Diff_stream_{i_stream}_test_{j}"
        # plot_graph_differences(
        #                             all_signals, 
        #                             all_labels,
        #                             file_diff_out1,
        #                             10,
        #                             do_show = False
        #                     )

        # # For variance analysis and chaos characterization
        # file_diff_out2 = f"{dir_diff_out}/Variance_stream_{i_stream}_test_{j}"
        # plot_variance_and_chaos_analysis(
        #     all_signals=all_signals,
        #     all_labels=all_labels,
        #     file_out=file_diff_out2, # variance_chaos_analysis.png
        #     reference_idx=3,  # Index of observation/ground truth
        #     compare_methods=True,  # Enable the comparison of both methods
        #     do_show=True
        # )

        # For predictability horizon analysis
        horizons = analyze_predictability_horizon(
            all_signals=all_signals,
            all_labels=all_labels,
            reference_idx=len(signals)  # Index of observation/ground truth (dynamically set to last index)
        )
        print(f"Estimated predictability horizon: {horizons['Average']} steps")
#        print(f"Estimated Lyapunov exponent: {horizons['Estimated Lyapunov-like exponent']}")



        # # Non-parametric chaos detection using local growth rates
        # file_diff_out3 = f"{dir_diff_out}/local_growth_stream_{i_stream}_test_{j}"

        # results = plot_local_growth_rates(
        #     all_signals=all_signals,
        #     all_labels=all_labels,
        #     file_out=file_diff_out3,
        #     reference_idx=3,  # Index of observation
        #     window_size=10,   # Size of analysis windows
        #     do_show=True
        # )

        # if results:
        #     print(f"Mean growth rate: {results['mean_growth_rate']:.4f}")
        #     print(f"Chaos onset detected at step: {results['chaos_onset']}")

        # # Alternative method using divergence ratios
        # file_diff_out4 = f"{dir_diff_out}/divergence_ratios_stream_{i_stream}_test_{j}"
        # ratio_results = plot_divergence_ratios(
        #     all_signals=all_signals,
        #     all_labels=all_labels,
        #     file_out=file_diff_out4,
        #     reference_idx=3,
        #     do_show=True
        # )

        # if ratio_results:
        #     print(f"Mean divergence ratio: {ratio_results['mean_divergence_ratio']:.4f}")
        #     print(f"Potential chaos onset at step: {ratio_results['chaos_onset']}")# Plot weights stats for the first method, stream, mode
if weight_history is not None:
    plot_weights_evolution(weight_history.weights_per_epoch, layer_index=1, weight_name='kernel', file = f'{dir_plot_lst[0][2]}/hist_weights.png')
    plot_final_weights(weight_history.weights_per_epoch[-1], layer_index=1, weight_name='kernel', file = f'{dir_plot_lst[0][2]}/weights.png')

# Generate row and column labels
row_labels = [f'P_{i+1}' for i in range(len(time_series_target))]
column_labels = [f'$test_{j}$' for j in range(num_tests)]

# Generate the LaTeX table for RMSE
latex_table_rmse = generate_error_table(all_rmse_values, row_labels, "rmse", num_tests)

# Generate a latex file
with open(f'{base_latex_dir}/vmdms_rmse.tex', 'w') as f:
    f.write(latex_table_rmse) # This func is only useful for documentation purposes


# Generate the LaTeX table for MAE
latex_table_mae = generate_error_table(all_mae_values, row_labels, "mae", num_tests)

# Generate a latex file
with open(f'{base_latex_dir}/vmdms_mae.tex', 'w') as f:
    f.write(latex_table_mae) # This func is only useful for documentation purposes


# Generate the LaTeX table for sMAPE
latex_table_smape = generate_error_table(all_smape_values, row_labels, "smape", num_tests)

# Generate a latex file
with open(f'{base_latex_dir}/vmdms_smape.tex', 'w') as f:
    f.write(latex_table_smape) # This func is only useful for documentation purposes

print("--- %s minutes ---" % ((time.time() - start_time) / 60))