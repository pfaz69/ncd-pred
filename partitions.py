import numpy as np
from latex_gen import generate_partition_table
from plot_results import compute_n_plot_spectrum, plot_dots_and_subsets


def make_n_plot_partitions(base_dir,file_spectrum, stream_modes, stream_modes_tr, stream_freqs_tr, stream_hatmodes_tr, thsh, chosen_dataset, Dirdata):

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
        freq_tr_lst, mode_tr_lst, mode_lst, freq_id_subsets_tr_lst = do_partition(i_stream_tr, mode_freqs_tr, freqs_tr, modes_tr, modes, thsh, bandwidth_tr_lst, chosen_dataset, Dirdata)
        mode_tr_llst.append(mode_tr_lst)
        mode_llst.append(mode_lst)
        freq_tr_llst.append(freq_tr_lst)
        freq_id_subsets_tr_llst.append(freq_id_subsets_tr_lst)
        file_subsets = f'{base_dir}/VMD_freq_subsets_{i_stream_tr}.png'
        plot_dots_and_subsets(stream_freqs_tr, freq_tr_lst, thsh/10, file_subsets, do_show = False)

    return mode_tr_llst, mode_llst, freq_tr_llst, freq_id_subsets_tr_llst




def do_partition(i_stream_tr, target_stream_freqs_tr, streams_freqs_tr, stream_modes_tr, stream_modes, thsh, bandwidth_lst, chosen_dataset, Dirdata):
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
    with open(f'Latex/{chosen_dataset}/{Dirdata}/output_{i_stream_tr}.tex', 'w') as f:
        f.write(generate_partition_table(freq_id_subsets_tr, 4)) # This func is only useful for documentation purposes, so the number of streams (4) is hardcoded

    return freq_subsets_tr, mode_subsets_tr, mode_subsets, freq_id_subsets_tr
