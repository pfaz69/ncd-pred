import os

# Get the name of the current Conda environment
conda_env = os.environ.get('CONDA_DEFAULT_ENV')




import tensorflow.keras.backend as K
#import keras.backend as K
import tensorflow as tf
import numpy as np
from tensorflow.keras.models import Model
from tensorflow.keras.layers import Input, Dense, SimpleRNN, LSTM, GRU, Flatten, Concatenate, Multiply, Lambda
from tensorflow.keras.layers import Attention, TimeDistributed
#from keras.models import Model
#from keras.layers import Input, Dense, SimpleRNN, LSTM, GRU, Flatten, Concatenate, Multiply, Lambda



# Check if the active environment is 'prediction'
if conda_env == 'prediction':
    print("The 'prediction' environment is active.")
    # Perform actions specific to the 'prediction' environment
    from tensorflow_addons.layers import ESN

else:
    print(f"The active environment is '{conda_env}'.")
    # Perform actions for other environments




class ANNModel:
    def __init__(
                    self, name, type_cell, units, in_vars, out_vars, 
                    out_steps, activation, epochs, labels, 
                    heuristic_weights, heuristic_method, weight_init=0, ensemble=True
                ):
        self.name = name
        self.hyperparameters = {
            'type_cell': type_cell,
            'units': units,
            'in_vars': in_vars,
            'out_vars': out_vars,
            'out_steps': out_steps,
            'activation': activation,
            'epochs': epochs
        }
        self.ANNModel_obj = None
        self.loss = None
        self.predict_direct = []
        self.predict_recursive = []
        self.loss_history = None
        self.labels = labels
        self.ensemble = ensemble
        self.heuristic_weights = heuristic_weights
        self.heuristic_method = heuristic_method
        self.weight_init = weight_init
        self.units = units

# def custom_loss(y_true, y_pred):
#     mse_loss = K.mean(K.square(y_true - y_pred))

#     entropy_loss = K.mean(K.binary_crossentropy(y_true, y_pred))  # Assuming binary entropy
#     alpha = 1  # Weight for MSE loss
#     beta = 1 - alpha   # Weight for entropy loss
#     combined_loss = alpha * mse_loss + beta * entropy_loss
#     return combined_loss



def custom_loss(y_true, y_pred):
    mse_loss_func = tf.keras.losses.MeanSquaredError() 
    mse_loss = mse_loss_func(y_true, y_pred)

    entropy_loss = tf.reduce_mean(tf.keras.losses.binary_crossentropy(y_true, y_pred))  # Assuming binary entropy
    alpha = 1  # Weight for MSE loss
    beta = 1 - alpha  # Weight for entropy loss
    combined_loss = alpha * mse_loss + beta * entropy_loss

    return combined_loss




def heuristic_loss(y_true, y_pred, model, heuristic_weights, weight_init, units):
    alpha = 1  # You can adjust this as needed
    mse_loss_func = tf.keras.losses.MeanSquaredError()
    mse_loss = mse_loss_func(y_true, y_pred)

    # Retrieve the LSTM layer
    lstm_layer = model.layers[1]  # Access the LSTM layer

    try:
        if weight_init == 0:
            lim_unit = units  # Inject heuristic weights only into input gate
        else:
            lim_unit = 4 * units  # Inject heuristic weights into the 4 input gates

        initialized_weights = np.zeros((len(heuristic_weights), lim_unit))
        for i in range(len(heuristic_weights)):
            initialized_weights[i, :lim_unit] = heuristic_weights[i]

        # Convert to tensor if necessary
        initialized_weights = tf.convert_to_tensor(initialized_weights, dtype=tf.float32)

        # Get the kernel tensor (input weights): shape (input_dim, 4 * units)
        kernel_weights = lstm_layer.trainable_weights[0]  # Kernel weights are the first trainable weight

        # Extract input gate weights (first part of kernel_weights)
        input_gate_weights = kernel_weights[:, :lim_unit]

        # Compute weight penalty
        weight_penalty_loss = tf.reduce_sum(tf.square(input_gate_weights - initialized_weights))

        # Combine MSE loss and weight penalty
        return mse_loss + alpha * weight_penalty_loss

    except Exception as e:
        print(f"Error in heuristic loss: {e}")
        raise e


def heuristic_attention1(input_layer, heuristic_weights):
    # NOTE this is probably BS as summing accross batch when there's a time dimension is unusual
    attention_scores = K.sum(input_layer * heuristic_weights, axis=1, keepdims=True)
    attention_scores = K.dot(input_layer, heuristic_weights)
    attention_weights = K.softmax(attention_scores, axis=0)  # Sum across the batch (axis 0)
    attention_weights = K.tile(attention_weights, [1, input_layer.shape[0], 1])
    return attention_weights

def heuristic_attention2(input_layer, heuristic_weights):
    # Sum across the time steps axis (axis=1) to get attention scores per stream
    attention_scores = K.sum(input_layer * heuristic_weights, axis=2, keepdims=True)  # Shape when debugging: [None, 1, 2]
    attention_weights = K.softmax(attention_scores, axis=1)  # Softmax over time steps

    # Reshape attention weights to match the time dimension
    attention_weights = K.tile(attention_weights, [1, 1, input_layer.shape[2]])  # Broadcast over T time steps
    return attention_weights

def heuristic_attention3(input_layer, heuristic_weights):
    # Sum across the streams axis (axis=2) to get attention scores per time step
    attention_scores = K.sum(input_layer * heuristic_weights, axis=1, keepdims=True)  # Shape when debugging: [None, 150, 1]
    attention_weights = K.softmax(attention_scores, axis=2)  # Softmax over streams

    # Tile the weights over the feature dimension to match the input
    attention_weights = K.tile(attention_weights, [1, input_layer.shape[1], 1])  # Broadcast over the streams (2 features)
    return attention_weights



def _set_cell(type_ann, units, input_shape, activation):
    if type_ann == "rnn":
        return SimpleRNN(units, input_shape=input_shape, activation=activation)
    elif type_ann == "esn":
        return ESN(units, input_shape=input_shape, activation=activation)
    elif type_ann == "gru":
        return GRU(units, input_shape=input_shape, activation=activation)
    elif type_ann == "lstm":
        return LSTM(units, input_shape=input_shape, activation=activation)
    elif type_ann == "mlp":
        return Dense(units, input_shape=input_shape, activation=activation)

def create_model(ANNModel_obj, input_shape):
    # NOTE: for the time being this only works with an LSTM based ANN, which has
    # 4 gates (hence 4 is hardcoded)

    # Input layer
    i_layer = Input(input_shape)
    
    # RNN/ANN layer
    m_layer = _set_cell(ANNModel_obj.hyperparameters['type_cell'], ANNModel_obj.hyperparameters['units'], input_shape, ANNModel_obj.hyperparameters['activation'][0])(i_layer)
    
    if ANNModel_obj.hyperparameters['type_cell'] == 'mlp':
        m_layer = Flatten()(m_layer)

    '''
    # Add an additional Dense layer before the output layers
    dense_layer = Dense(units=ANNModel_obj.hyperparameters['units'], activation=ANNModel_obj.hyperparameters['activation'][0])(m_layer)
    
    # Create the output layers first (to ensure model is created)
    o_layers = []
    for _ in range(ANNModel_obj.hyperparameters['out_vars']):
        o_layers.append(Dense(units=ANNModel_obj.hyperparameters['out_steps'], activation=ANNModel_obj.hyperparameters['activation'][1])(dense_layer))
    '''    

    #tmp pao Begin
    # Attention mechanism
    #attention = Attention()([m_layer, m_layer])  # Self-attention layer
    #m_layer = Concatenate()([m_layer, attention])  # Combine LSTM output and attention weights

    # Dense layer for final output
    #outputs = TimeDistributed(Dense(1))(m_layer)  # Forecast solar radiation for each timestep
    #tmp pao End


    # Create the output layers first (to ensure model is created)
    o_layers = []
    for _ in range(ANNModel_obj.hyperparameters['out_vars']):
        o_layers.append(Dense(units=ANNModel_obj.hyperparameters['out_steps'], activation=ANNModel_obj.hyperparameters['activation'][1])(m_layer))
    
    # Create the model
    ANNModel_obj.ANN_model = Model(inputs=i_layer, outputs=o_layers)
    ANNModel_obj.loss = custom_loss
    
    # Custom Loss Function
    if ANNModel_obj.heuristic_method == 0:
        # Overwrite loss
        ANNModel_obj.loss = lambda y_true, y_pred: heuristic_loss(y_true, y_pred, ANNModel_obj.ANN_model, ANNModel_obj.heuristic_weights, ANNModel_obj.weight_init, ANNModel_obj.units)
    
    # Heuristic-guided Attention
    elif ANNModel_obj.heuristic_method in [1, 2, 3]:

        if ANNModel_obj.heuristic_method == 1:
            attention_weights = heuristic_attention1(i_layer, ANNModel_obj.heuristic_weights)
        elif ANNModel_obj.heuristic_method == 2:
            attention_weights = heuristic_attention2(i_layer, ANNModel_obj.heuristic_weights)
        elif ANNModel_obj.heuristic_method == 3:
            attention_weights = heuristic_attention3(i_layer, ANNModel_obj.heuristic_weights)
        
        

        # Apply element-wise multiplication between i_layer and attention_weights
        m_layer = Multiply()([i_layer, attention_weights])
        
        # Concatenate the original input with the weighted input
        m_layer = Concatenate()([i_layer, attention_weights])

    # Weight Initialization Method
    if ANNModel_obj.weight_init in [0, 1]:
        if ANNModel_obj.heuristic_weights is not None:
            input_dim = input_shape[1]  
            units = ANNModel_obj.hyperparameters['units']  
            kernel_weights = np.zeros((input_dim, 4 * units))  # Initialize kernel for all gates
            if ANNModel_obj.weight_init == 0:
                lim_unit = units# Inject heuristic weights only into input gate
            else:
                lim_unit = 4*units# Inject heuristic weights into the 4 input gates

            for i in range(len(ANNModel_obj.heuristic_weights)):
                kernel_weights[i, :lim_unit] = ANNModel_obj.heuristic_weights[i]  

            recurrent_kernel_weights = np.zeros((units, 4 * units))  # Recurrent kernel (zeros)
            bias_weights = np.zeros((4 * units,))  # Bias (zeros)

            ANNModel_obj.ANN_model.layers[1].set_weights([kernel_weights, recurrent_kernel_weights, bias_weights])
            

        else:
            # If heuristic_weights is None, no weight initialization
            pass

