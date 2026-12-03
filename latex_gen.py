import numpy as np
from plot_results import plot_cumulative_RMSEs

# ***************** PARTITION FUNCS
# This func is only useful for documentation purposes
def generate_partition_table(freq_id_subsets_tr, num_streams):
    # Start the table
    latex_table = "\\begin{tabular}{|p{.18cm}|" + "p{.25cm}|"*(len(freq_id_subsets_tr)-2) + "p{.36cm}|p{.36cm}|p{.36cm}|}\n"
    latex_table += "\\hline\n"
    # Add the header
    latex_table += "\\rowcolor{gray!25}\n"
    latex_table += " & ".join([""] + ["$M_{" + str(i+1) + "}$" for i in range(len(freq_id_subsets_tr))]) + "\\\\\n"
    latex_table += "\\hline\n"
    # Add the rows
    for i_stream in range(num_streams):
        row = ["\\cellcolor{gray!25}\n$P_" + str(i_stream+1) + "$"]
        for i_mode in range(len(freq_id_subsets_tr)):
            # Check all possible indices
            found = False
            for i in range(i_stream*len(freq_id_subsets_tr), (i_stream+1)*len(freq_id_subsets_tr)):
                if i in freq_id_subsets_tr[i_mode]:
                    row.append(str(i - i_stream*len(freq_id_subsets_tr)+1))  # Add the actual index if it belongs to the set
                    found = True
                    break
            if not found:
                row.append(" ")  # Leave the cell empty if it does not belong to the set
        latex_table += " & ".join(row) + "\\\\\n"
        latex_table += "\\hline\n"
    # End the table
    latex_table += "\\end{tabular}"
    return latex_table


def generate_error_table(all_error_values, row_labels, algorithm_keys, type_error, num_tests=3):
    """
    Generate a comparison table for error values between two algorithms.
    
    Parameters:
        all_error_values (list): List of error values for each test/stream
        row_labels (list): Labels for table rows (e.g., P1, P2)
        algorithm_keys (list): List of algorithm keys to compare
        type_error (str): Type of error metric being compared (e.g., "rmse", "mae")
        num_tests (int): Number of tests per stream
        
    Returns:
        str: LaTeX table as a string
    """
    # Ensure we have exactly two algorithm keys for comparison
    if len(algorithm_keys) != 2:
        raise ValueError("This function requires exactly two algorithm keys for comparison")
    
    alg1, alg2 = algorithm_keys
    
    latex_table = "\\begin{table}[!htbp]\n"
    latex_table += "\\centering\n"
    latex_table += f"\\caption{{Comparison of {type_error} values ({alg1} vs {alg2}).}}\n"
    latex_table += "\\begin{tabular}{|c|c|c|c|}\n"
    latex_table += "\\hline\n"
    latex_table += f"\\textbf{{{type_error.upper()}}} & \\textbf{{{alg1}}} & \\textbf{{{alg2}}} & $\\Delta$\\textbf{{\\%}} \\\\\n"
    latex_table += "\\hline\n"
    
    assert(num_tests == len(all_error_values)//len(row_labels))
    
    for j in range(len(row_labels)):
        error_values_label = [all_error_values[i] for i in range(num_tests*j, num_tests*(j+1))]
        
        for i, error_values in enumerate(error_values_label):
            # Calculate percentage difference
            diff_percent = ((error_values[1]-error_values[0])/(error_values[1]+error_values[0]))*100
            latex_table += f"${row_labels[j]}$ - Slot {i+1} & {error_values[0]:.3f} & {error_values[1]:.3f} & {diff_percent:.3f} \\\\\n"
        
        latex_table += "\\hline\n"

        # Calculate average for this row label
        avg_error_0 = np.mean([val[0] for val in error_values_label])
        avg_error_1 = np.mean([val[1] for val in error_values_label])
        avg_diff_percent = ((avg_error_1-avg_error_0)/(avg_error_1+avg_error_0))*100
        
        latex_table += f"\\textbf{{Average ${row_labels[j]}$}} & \\textbf{{{avg_error_0:.3f}}} & \\textbf{{{avg_error_1:.3f}}} & \\textbf{{{avg_diff_percent:.3f}}} \\\\\n"
        latex_table += "\\hline\n"

    latex_table += "\\end{tabular}\n"
    latex_table += f"\\label{{tab:{type_error}}}\n"
    latex_table += "\\end{table}\n"
    
    return latex_table


# def generate_composite_error_table(all_error_values, row_labels, algorithm_keys, highlight_first_row=False, selected_metrics=None):
#     """
#     Generate a LaTeX table with error metrics for multiple algorithms.
    
#     Parameters:
#         all_error_values (dict): Dictionary with error metrics as keys and values as lists of errors.
#         row_labels (list): Labels for the rows (e.g., ["P1", "P2"]).
#         algorithm_keys (list): Keys for the algorithms to include (e.g., ["alg1", "alg2", "alg3"]).
#         highlight_first_row (bool): Whether to highlight the first row.
#         selected_metrics (list, optional): List of metric keys to include in the table. 
#                                            If None, include all metrics.
    
#     Returns:
#         str: LaTeX table as a string.
#     """
#     # If no metrics specified, use all available metrics
#     if selected_metrics is None:
#         selected_metrics = list(all_error_values.keys())
#     else:
#         # Make sure all selected metrics exist in the error values
#         for metric in selected_metrics:
#             if metric not in all_error_values:
#                 raise KeyError(f"Selected metric '{metric}' not found in error values")
    
#     # Filter error values to include only selected metrics
#     filtered_error_values = {k: all_error_values[k] for k in selected_metrics}
    
#     # Determine the total number of data columns: one for each error type per algorithm.
#     total_columns = len(algorithm_keys) * len(filtered_error_values)
    
#     # Start building the LaTeX table
#     latex_table = "\\begin{table}[!htbp]\n"
#     latex_table += "\\centering\n"
#     latex_table += "\\footnotesize\n"
#     latex_table += "\\caption{Forecasting error metrics for the proposed method and other methods}\n"
#     latex_table += "\\label{tab:metrics_all}\n"
    
#     # Use fixed-width columns with centered text:
#     # First column: width=1.2cm, remaining columns: width=0.8cm.
#     latex_table += ("\\begin{tabular}{|>{\\centering\\arraybackslash}p{1.2cm}|" +
#                     ">{\\centering\\arraybackslash}p{0.8cm}|" * total_columns + "}\n")
#     latex_table += "\\hline\n"

#     # Header with error types and method names
#     latex_table += ("\\multirow{2}{*}{} & " +
#                     " & ".join([f"\\multicolumn{{{len(algorithm_keys)}}}{{c|}}{{\\textbf{{{metric.upper()}}}}}"
#                                 for metric in filtered_error_values.keys()]) + " \\\\\n")
    
#     latex_table += "\\cline{2-" + str(total_columns + 1) + "}\n"
#     latex_table += (" & " +
#                     " & ".join([f"\\textbf{{{header}}}" for _ in filtered_error_values.keys() for header in algorithm_keys]) +
#                     " \\\\\n")
#     # latex_table += "\\hline\n"

#     # Define color codes with dynamic intensity based on ranking
#     # This handles any number of algorithms by creating a gradient.
#     def get_color(rank, total_ranks):
#         if rank == 0:  # Best result
#             return "\\cellcolor{white}"
#         else:
#             # Calculate intensity as percentage (0-100)
#             intensity = int(100 * rank / (total_ranks - 1)) if total_ranks > 1 else 0
#             return f"\\cellcolor{{red!{intensity}}}"
            
#     # For backward compatibility, keep the old map for ≤ 3 algorithms.
#     if len(algorithm_keys) <= 3:
#         color_map = {0: "\\cellcolor{white}", 1: "\\cellcolor{red!20}", 2: "\\cellcolor{red!60}"}
#     else:
#         # Create a map with entries for all possible ranks.
#         color_map = {i: get_color(i, len(algorithm_keys)) for i in range(len(algorithm_keys))}

#     # Populate rows with error values, using white for min, light red for second best, dark red for worst.
#     num_tests = len(next(iter(filtered_error_values.values()))) // len(row_labels)
#     for j, row_label in enumerate(row_labels):
#         for slot in range(num_tests):
#             # Determine if this is the first row (P1-Slot1) to highlight.
#             is_first_row = (j == 0 and slot == 0)
            
#             if is_first_row and highlight_first_row:
#                 # Add thicker line before the first row.
#                 latex_table += "\\hline\\hline\n"
            
#             latex_table += f"${row_label}$ - Slot {slot + 1} & "
#             row_content = []
#             for error_type, error_values in filtered_error_values.items():
#                 row_error_values = error_values[num_tests * j + slot]
#                 sorted_indices = sorted(range(len(row_error_values)), key=lambda k: row_error_values[k])

#                 # Apply color coding based on ranking.
#                 row_content.extend(
#                     [f"{color_map[sorted_indices.index(idx)]} {row_error_values[idx]:.4f}" 
#                      for idx in range(len(row_error_values))]
#                 )
#             latex_table += " & ".join(row_content) + " \\\\\n"
            
#             if is_first_row and highlight_first_row:
#                 # Add thicker line after the first row.
#                 latex_table += "\\hline\\hline\n"
#             else:
#                 latex_table += "\\hline\n"

#     # Finish the LaTeX table
#     latex_table += "\\end{tabular}\n"
#     latex_table += "\\end{table}\n"
    
#     return latex_table

def generate_composite_error_table(all_error_values, row_labels, algorithm_keys, highlight_first_row=False, selected_metrics=None):
    """
    Generate a LaTeX table with error metrics for multiple algorithms.
    
    Parameters:
        all_error_values (dict): Dictionary with error metrics as keys and values as lists of errors
        row_labels (list): Labels for the rows (e.g., ["P1", "P2"])
        algorithm_keys (list): Keys for the algorithms to include (e.g., ["alg1", "alg2", "alg3"])
        highlight_first_row (bool): Whether to highlight the first row
        selected_metrics (list, optional): List of metric keys to include in the table. 
                                          If None, include all metrics.
    
    Returns:
        str: LaTeX table as a string
    """
    # If no metrics specified, use all available metrics
    if selected_metrics is None:
        selected_metrics = list(all_error_values.keys())
    else:
        # Make sure all selected metrics exist in the error values
        for metric in selected_metrics:
            if metric not in all_error_values:
                raise KeyError(f"Selected metric '{metric}' not found in error values")
    
    # Filter error values to include only selected metrics
    filtered_error_values = {k: all_error_values[k] for k in selected_metrics}
    
    # Start building the LaTeX table
    latex_table = "\\begin{table}[!htbp]\n"
    latex_table += "\\centering\n"
    latex_table += "\\footnotesize\n"
    latex_table += "\\caption{Forecasting error metrics for the proposed method and other methods}\n"
    latex_table += "\\label{tab:metrics_all}\n"
    latex_table += "\\begin{tabular}{|l|" + "l" * len(algorithm_keys) * len(filtered_error_values) + "|}\n"
    latex_table += "\\hline\n"

    # Header with error types and method names
    latex_table += "\\multirow{2}{*}{} & " + " & ".join([f"\\multicolumn{{{len(algorithm_keys)}}}{{c|}}{{\\textbf{{{metric.upper()}}}}}" for metric in filtered_error_values.keys()]) + " \\\\\n"
    latex_table += "\\cline{2-" + str(len(algorithm_keys) * len(filtered_error_values) + 1) + "}\n"
    latex_table += " & " + " & ".join([f"\\textbf{{{header}}}" for _ in filtered_error_values.keys() for header in algorithm_keys]) + " \\\\\n"
    #latex_table += "\\hline\n"

    # Define color codes with dynamic intensity based on ranking
    # This handles any number of algorithms by creating a gradient
    def get_color(rank, total_ranks):
        if rank == 0:  # Best result
            return "\\cellcolor{white}"
        else:
            # Calculate intensity as percentage (0-100)
            intensity = int(100 * rank / (total_ranks - 1)) if total_ranks > 1 else 0
            return f"\\cellcolor{{red!{intensity}}}"
            
    # For backward compatibility, keep the old map for ≤ 3 algorithms
    if len(algorithm_keys) <= 3:
        color_map = {0: "\\cellcolor{white}", 1: "\\cellcolor{red!20}", 2: "\\cellcolor{red!60}"}
    else:
        # Create a map with entries for all possible ranks
        color_map = {i: get_color(i, len(algorithm_keys)) for i in range(len(algorithm_keys))}

    # Populate rows with error values, using white for min, light red for second best, dark red for worst
    num_tests = len(next(iter(filtered_error_values.values()))) // len(row_labels)
    for j, row_label in enumerate(row_labels):
        for slot in range(num_tests):
            # Determine if this is the first row (P1-Slot1) to highlight
            is_first_row = (j == 0 and slot == 0)
            
            if is_first_row and highlight_first_row:
                # Add thicker line before the first row
                latex_table += "\\hline\\hline\n"
            
            latex_table += f"${row_label}$ - Slot {slot + 1} & "
            row_content = []
            for error_type, error_values in filtered_error_values.items():
                row_error_values = error_values[num_tests * j + slot]
                sorted_indices = sorted(range(len(row_error_values)), key=lambda k: row_error_values[k])

                # Apply color coding based on ranking
                row_content.extend([f"{color_map[sorted_indices.index(idx)]} {row_error_values[idx]:.4f}" for idx in range(len(row_error_values))])
            latex_table += " & ".join(row_content) + " \\\\\n"
            
            if is_first_row and highlight_first_row:
                # Add thicker line after the first row
                latex_table += "\\hline\\hline\n"
            else:
                latex_table += "\\hline\n"

    # Finish the LaTeX table
    latex_table += "\\end{tabular}\n"
    latex_table += "\\end{table}\n"
    
    return latex_table

def generate_comparison_table(all_error_values, row_labels, algorithm_keys, comparison_keys, selected_metrics=None):
    """
    Create a table comparing two specific algorithms from a larger set.
    
    Parameters:
        all_error_values (dict): Dictionary with error metrics as keys and values as lists of errors
        row_labels (list): Labels for the rows (e.g., ["P1", "P2"])
        algorithm_keys (list): All algorithm keys available
        comparison_keys (list): Two algorithm keys to compare
        selected_metrics (list, optional): List of metric keys to include in the table.
    
    Returns:
        str: LaTeX table as a string
    """
    # Validate comparison keys
    if len(comparison_keys) != 2:
        raise ValueError("comparison_keys must contain exactly two algorithm keys")
        
    for key in comparison_keys:
        if key not in algorithm_keys:
            raise ValueError(f"Comparison key '{key}' not found in algorithm_keys")
    
    # Filter metrics if needed
    if selected_metrics is None:
        selected_metrics = list(all_error_values.keys())
    
    # Create a new dictionary with only the selected algorithms
    comparison_error_values = {}
    
    # Find the indices of the comparison algorithms
    try:
        indices = [algorithm_keys.index(key) for key in comparison_keys]
    
        # Create a new error values dictionary with only the comparison algorithms
        for metric in selected_metrics:
            if metric in all_error_values:
                comparison_error_values[metric] = []
                for row in all_error_values[metric]:
                    # Extract only the values from the comparison algorithms
                    comparison_error_values[metric].append([row[idx] for idx in indices])
        
        # Generate the table with only the comparison algorithms
        return generate_composite_error_table(
            comparison_error_values, 
            row_labels, 
            comparison_keys,
            highlight_first_row=True
        )
    except ValueError as e:
        print(f"Error generating comparison table: {e}")
        return None


if __name__ == "__main__":
    # source_path = "H24_tau1.0_init4_ep15_es1_scale(-0.6, 0.6)_thshPart0.05_GrW0_K6_2005-2023"
    # chosen_dataset = "Solar_Radiation_Torino"
    # num_tests = 9
    source_path = "H48_tau1.0_init4_ep15_es1_scale(-0.6, 0.6)_thshPart0.05_GrW0_K12_WNaive"
    chosen_dataset = "fincantieri"
    num_tests = 3
    
    num_signals = 4
    
    # Define algorithm keys - these can be any strings
    algorithm_keys = ['VMDMS', 'NAIVE_PERSISTENCE','NAIVE_SEASONAL']#['NO_DECOMP', 'VMD', 'MVMD', 'VMDMS', 'NCVMD'] 
    
    # Try to load the dictionary format first
    try:
        print("Attempting to load dictionary format...")
        data_load = np.load(f'Results/{chosen_dataset}/{source_path}/arrays_dict.npz', allow_pickle=True)
        results_dict = data_load['results_dict'].item()
        tests_dict = data_load['tests_dict'].item()
        
        # Get method names and stream names from the dictionary
        method_names = list(results_dict.keys())
        stream_names = list(results_dict[method_names[0]].keys())
        
        # Initialize result arrays for each algorithm
        algorithm_results = {key: [] for key in algorithm_keys}
        observations = []
        
        # Extract data from dictionaries
        for i_stream, stream_name in enumerate(stream_names):
            for j in range(num_tests):
                test_id = f"test_{j}"
                
                # Get data for each algorithm if available
                all_data_available = True
                for idx, alg_key in enumerate(algorithm_keys):
                    if alg_key not in results_dict or stream_name not in results_dict[alg_key] or test_id not in results_dict[alg_key][stream_name]:
                        print(f"Warning: Missing data for algorithm {alg_key}, stream {stream_name}, test {test_id}")
                        all_data_available = False
                        break
                
                # Skip if any algorithm is missing for this stream/test
                if not all_data_available:
                    continue
                
                # Get test data
                observation = tests_dict[stream_name][test_id]
                
                # Append results to the lists
                for alg_key in algorithm_keys:
                    algorithm_results[alg_key].append(np.squeeze(results_dict[alg_key][stream_name][test_id]).reshape(-1,1))
                
                observations.append(np.squeeze(observation).reshape(-1,1))
        
        print(f"Successfully loaded datasets from dictionary format")
        
    except (FileNotFoundError, KeyError) as e:
        print(f"Dictionary format loading failed: {e}")
        print("Falling back to legacy array format...")
        
        # Legacy format loading - this would need to be adapted based on the structure
        data_arrays = np.load(f'Results/{chosen_dataset}/{source_path}/arrays.npz')
        loaded_results = data_arrays['results']
        loaded_tests = data_arrays['tests']
        
        # Initialize result arrays
        algorithm_results = {key: [] for key in algorithm_keys}
        observations = []

        # You would need to adapt this part based on how your arrays are structured
        num_algs = len(algorithm_keys)
        for i_stream in range(num_signals):
            for j in range(num_tests):
                for idx, alg_key in enumerate(algorithm_keys):
                    signal_idx = idx * (num_signals * num_tests) + i_stream * num_tests + j
                    if signal_idx < len(loaded_results):
                        signal = np.squeeze(loaded_results[signal_idx]).reshape(-1,1)
                        algorithm_results[alg_key].append(signal)
                
                observation = np.squeeze(loaded_tests[j + i_stream * num_tests]).reshape(-1,1)
                observations.append(observation)

    # Convert lists to numpy arrays for consistency
    for alg_key in algorithm_keys:
        algorithm_results[alg_key] = np.array(algorithm_results[alg_key])
    observations = np.array(observations)

    # Crop Data if needed
    crop_div = 1  # Arbitrary division factor
    for alg_key in algorithm_keys:
        if len(algorithm_results[alg_key]) > 0:
            algorithm_results[alg_key] = algorithm_results[alg_key][:, :algorithm_results[alg_key].shape[1] // crop_div, :]
    
    if len(observations) > 0:
        observations = observations[:, :observations.shape[1] // crop_div, :]    

    # Initialize dictionaries to store all error values for each algorithm pair
    error_metrics = {
        "rmse": [],
        "mae": [],
        "smape": [],
        #"mase": [],
        #"rmsse": []
    }
    
    # Calculate metrics for all algorithm pairs
    for idx in range(len(observations)):
        # Calculate metrics for each algorithm
        current_results = []
        
        # Prepare results for all algorithms for this observation
        for alg_key in algorithm_keys:
            if idx < len(algorithm_results[alg_key]):
                current_results.append(algorithm_results[alg_key][idx])
        
        if len(current_results) == len(algorithm_keys):
            # Calculate metrics for all algorithms against the observation
            file_out = f"Latex/plot_test/plot_comparison_{idx}"


            if chosen_dataset == "Solar_Radiation_Torino" and idx < num_tests:
                threshold = 0.1#0.0#
                cap_func = np.array(
                    [0] * len(observations[0]) 
                    if max(observations[idx + num_tests]) == 0 
                    else [
                        obs / max(observations[idx + num_tests]) * max(observations[idx]) 
                        for obs in observations[idx + num_tests]
                    ]
                )

            else:
                threshold = None
                cap_func = None

            metrics = plot_cumulative_RMSEs(
                current_results,
                observations[idx],
                algorithm_keys,
                file_out,
                threshold,
                cap_func,
            )

            #tmp pao to compute shorter horizons
            # steps = 36
            # metrics = plot_cumulative_RMSEs(
            #     [current_results[0][:steps], current_results[1][:steps], current_results[2][:steps]],
            #     observations[idx][:steps],
            #     algorithm_keys,
            #     file_out,
            #     threshold,
            #     cap_func,
            # )

            
            # Unpack the returned metrics
            rmse, mae, smape, mase, rmsse = metrics
            
            # Store the metrics
            error_metrics["rmse"].append(rmse)
            error_metrics["mae"].append(mae)
            error_metrics["smape"].append(smape)
            #error_metrics["mase"].append(mase)
            #error_metrics["rmsse"].append(rmsse)

    # Determine number of unique streams from observations shape
    num_unique_streams = len(observations) // num_tests
    row_labels = [f"P{i+1}" for i in range(num_unique_streams)]

    # Create lists for each metric with format matching algorithm_keys order
    # This step reorganizes the data to match the expected format for the table generation
    all_error_values = {}
    
    for metric_name in error_metrics:
        all_error_values[metric_name] = []
        
        # For each observation's metrics, create a list in the order of algorithm_keys
        for metric_values in error_metrics[metric_name]:
            all_error_values[metric_name].append([metric_values[algorithm_keys.index(alg)] for alg in algorithm_keys])

    # Normalize RMSE and MAE if needed
    if len(observations) > 0:
        normalization_vector = np.max(observations, axis=1)
        all_error_values['nrmse'] = (100*(np.array(all_error_values['rmse'])/normalization_vector)).tolist()
        all_error_values['nmae'] = (100*(np.array(all_error_values['mae'])/normalization_vector)).tolist()

    # Generate LaTeX tables with selected metrics
    # Example 1: Only RMSE and SMAPE
    selected_metrics = ["nrmse", "nmae", "smape"]
    latex_table_selected = generate_composite_error_table(
        all_error_values, 
        row_labels, 
        algorithm_keys, 
        highlight_first_row=True, 
        selected_metrics=selected_metrics
    )
    
    # Example 2: All available metrics
    latex_table_all = generate_composite_error_table(
        all_error_values, 
        row_labels, 
        algorithm_keys, 
        highlight_first_row=True
    )
    
    # Generate table comparing just two algorithms, with selected metrics
    # For example, compare the first and last algorithms
    comparison_keys = [algorithm_keys[0], algorithm_keys[-1]]
    latex_table_comparison = generate_comparison_table(
        all_error_values, 
        row_labels, 
        algorithm_keys,
        comparison_keys,
        selected_metrics=selected_metrics
    )

    # Save the generated LaTeX tables to .tex files
    with open('Latex/composite_metrics_selected.tex', 'w') as f:
        f.write(latex_table_selected)
        
    with open('Latex/composite_metrics_all.tex', 'w') as f:
        f.write(latex_table_all)
        
    if latex_table_comparison is not None:
        with open('Latex/comparison_metrics_selected.tex', 'w') as f:
            f.write(latex_table_comparison)
        
    print("LaTeX tables generated successfully!")