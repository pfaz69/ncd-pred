def weighted_average_granger(granger_dict, central_frequency):
    # Extract frequencies from the dictionary keys
    frequencies_set = list(granger_dict.keys())

    # Find the two closest frequencies
    sorted_frequencies = sorted(frequencies_set, key=lambda x: abs(x - central_frequency))
    closest_freq1, closest_freq2 = sorted_frequencies[:2]

    # Find the corresponding granger coefficients
    granger1 = granger_dict[closest_freq1]
    granger2 = granger_dict[closest_freq2]

    # Compute weights based on distance to central frequency
    weight1 = 1 / abs(closest_freq1 - central_frequency)
    weight2 = 1 / abs(closest_freq2 - central_frequency)
    total_weight = weight1 + weight2

    # Compute weighted average
    weighted_average = (granger1 * weight1 + granger2 * weight2) / total_weight

    return weighted_average


if __name__ == "__main__":
    # Example usage
    frequencies_set = [0.1, 0.2, 0.3, 0.4, 0.5]
    granger_coefficients = [1.0, 2.5, 0.1, 1.5, 2.5]

    # Create the dictionary
    granger_dict = dict(zip(frequencies_set, granger_coefficients))
    central_frequency = 0.25
    result = weighted_average_granger(granger_dict, central_frequency)
    print(result)
