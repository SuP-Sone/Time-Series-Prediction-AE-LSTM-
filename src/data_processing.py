import subprocess
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset
from matplotlib import pyplot as plt
plt.style.use('fivethirtyeight')

class TrafficDataset(Dataset):
    def __init__(self, dataset, set_='train'):
        self.x_train = dataset['train']['X'].copy()
        self.x = dataset[set_]['X'].copy()
        self.y = dataset[set_]['y'].copy()
        self.f = dataset[set_]['f'].copy()

        #self.mu = np.mean(self.x.reshape(-1,self.x.shape[-1]),axis=0)[:4]
        #self.std = np.std(self.x.reshape(-1,self.x.shape[-1]),axis=0)[:4]
        #self.x[:,:,:4] = (self.x[:,:,:4] - self.mu) / self.std
        #self.x[np.isnan(self.x)] = 0
        #self.y[:,:,:4] = (self.y[:,:,:4] - self.mu) / self.std

    def __len__(self):
        return len(self.y)

    def __getitem__(self, idx):
        x = torch.Tensor(self.x[:,:,:][idx]).float()
        y = torch.Tensor(self.y[:,:][idx]).float()
        f = torch.Tensor(self.f[:,:,:][idx]).float()
        return x, y, f

def features_processing(data, data_to_pred):
    
    data['dt'] = pd.to_datetime(data['dt'])
    
    data['hour'] = data['dt'].dt.hour
    # cyclic encoding for hours
    data['hour_sin'] = np.sin(2 * np.pi * data['hour']/24) 
    data['hour_cos'] = np.cos(2 * np.pi * data['hour']/24)
    
    data['day_of_week'] = data['dt'].dt.dayofweek
    data['day_of_week_sin'] = np.sin(2 * np.pi * data['day_of_week']/7)
    data['day_of_week_cos'] = np.cos(2 * np.pi * data['day_of_week']/7)
    
    data['is_weekend'] = data['dt'].apply(lambda x: x.weekday() >= 5).astype(int)
    
    data['month'] = data['dt'].dt.month
    # cyclic encoding for months
    data['month_sin'] = np.sin(2 * np.pi * data['month']/12)
    data['month_cos'] = np.cos(2 * np.pi * data['month']/12)
    
    data_columns = data.columns.tolist()
    data_columns.remove('dt')
    #data_columns.remove('hour')
    #data_columns.remove('month')
    data = data[data_columns]
    
    if 'Holidays' in data_columns:
        
        data_columns.remove('Holidays')
        data_columns.append('Holidays')
        data = data[data_columns]
    
        # ## 24 onehot Holidays (onehot encoding for 24 hours)
        # holidays = data["Holidays"].values
        # temp_holidays = []
        # count = 0
        
        # for val in holidays:
        #     if val == 1:
        #         count += 1
        #         if count > 24:
        #             count = 1
        #         temp_holidays.append(count)
        #     else:
        #         count = 0
        #         temp_holidays.append(count)
                
        # encoded_holidays = pd.get_dummies(temp_holidays, prefix="C").values
        # encoded_holidays = encoded_holidays.astype(int)
        # encoded_df = pd.DataFrame(encoded_holidays,columns=[f"Hol{i}" for i in range(1, encoded_holidays.shape[1] + 1)])
        # data = pd.concat([data, encoded_df], axis=1)


        ## binary onehot Holidays (onehot encoding for holidays)
        holidays = data['Holidays'].values
        encoded_holidays = pd.get_dummies(holidays, prefix = 'C').values
        encoded_holidays = encoded_holidays.astype(int)
        encoded_df = pd.DataFrame(encoded_holidays, columns = [f"Hol{i}" for i in range(1, encoded_holidays.shape[1]+1)])
        data = pd.concat([data, encoded_df], axis=1)

        data = data[[data_to_pred] + [col for col in data.columns if col != data_to_pred]]
        
    return data

#To shift the features 
def series_to_supervised(data, n_in, n_out, dropnan=True):
    n_vars = 1 if type(data) is list else data.shape[1]
    df = pd.DataFrame(data)
    cols, names = [], []
    # input sequence (t-n, ... t-1)
    for i in range(n_in, 0, -1):
        cols.append(df.shift(i))
        names += [('var%d(t-%d)' % (j + 1, i)) for j in range(n_vars)]
    # forecast sequence (t, t+1, ... t+n)
    for i in range(0, n_out):
        cols.append(df.shift(-i))
        if i == 0:
            names += [('var%d(t)' % (j + 1)) for j in range(n_vars)]
        else:
            names += [('var%d(t+%d)' % (j + 1, i)) for j in range(n_vars)]
    # put it all together
    agg = pd.concat(cols, axis=1)
    agg.columns = names
    # drop rows with NaN values
    if dropnan:
        agg.dropna(inplace=True)
    return agg


def create_samples(data, history_length, target_length, data_to_predict):
    XX = np.zeros([len(range(history_length, len(data)-target_length)),history_length,data.shape[1]])
    X_features = data.drop(data_to_predict,axis = 1).values
    y = []
    X = []
    j = 0
    

    for i in range(history_length, len(data)-target_length):
        
        XX[j,:,-1] = data[data_to_predict].iloc[i - history_length:i].values
        XX[j,:,:-1] = np.tile(X_features[i: target_length+i,:], (int(history_length/target_length),1))
        X.append(data.iloc[i - history_length:i].values)
        y.append(data[data_to_predict].iloc[i: target_length+i].values)
        j = j+1
        
    return np.array(X), np.array(y), np.array(XX)

def plot_prediction_and_PI(prediction, lb, ub, color_mean=None, color_shading=None):
    # plot the shaded range of the confidence intervals
    plt.fill_between(range(prediction.shape[0]), ub, lb,
                    color=color_shading, alpha=0.4)
    # plot the mean on top
    plt.plot(prediction, color_mean)
    

def data_differencing(data, tp, pp, data_to_pred, n_features):
    
    Y_values = pd.DataFrame(data[data_to_pred])
    for i in range(tp):
        Y_values[tp - i] = Y_values[data_to_pred].shift(tp - i)            # shift the arrival_rate to history_length (tp) hours

    Y_values = Y_values.dropna()
    Y_values.columns = Y_values.columns.astype(str)
    
    Y_values = Y_values.values
    target_norm = Y_values[:,1].copy()                        # the original Y_values
    target = Y_values[:,0].copy()                             # history_length (tp, 168 hr) shifted
    
    Y_label = []
    Y_norm = []

    for i in range(len(Y_values)):
        Y_values[i,:] = Y_values[i,:] - Y_values[i,1]         # the shifted Y_values are substracted by the original Y_values (for input training samples, data differencing)
        
    Y_encoder_ = Y_values[:-pp,1:].copy()                      # Y_values[:,1] is the original data and the rest are shifted by 1-hr until tp-hr

    for i in range(len(target)-pp):
        row = target[i:i+pp]                                   # tp hr shifted
        row_norm = target_norm[i:i+pp]                         # the original Y_values
        Y_label.append(row)
        Y_norm.append(row_norm)
        
    Y_label = np.array(Y_label)                               # starts from 168
    Y_norm = np.array(Y_norm)                                 # starts from 0

    Y_label = Y_label - Y_norm                                # for target sample, data differencing
    
    X_values = data.drop(data_to_pred, axis = 1).values                    # remove arrival_rate and keep only features
    X_reframed = series_to_supervised(X_values, tp, 1)                     # shift the each feature to history_length (tp) hours
    X_reframed = X_reframed.values


    # Get features outside the predicted label period
    external_feature_all = X_reframed[:,-n_features:].copy()                 # tp hr shifted Features, starts from 168
    external_feature_start = X_reframed[:,:n_features].copy()                # Features from the start, starts from 0

    diff_feature = external_feature_all - external_feature_start            # features differencing (same timeline with target samples, considering we know future feature data)
    external_feature = []
    for i in range(len(diff_feature)-pp):
        row_E = diff_feature[i:i+pp]
        external_feature.append(row_E)
    external_feature = np.array(external_feature)

    features = []
    for i in range(len(X_values)-tp):                                       # features from the start for input training samples (features of historical input data)
        row_f = X_values[i:i+tp,:]
        features.append(row_f)
    features = np.array(features[:-pp])

    Y_encoder = np.concatenate((features, Y_encoder_[:, :, np.newaxis]), axis=2)       # combined historical (past 168) data_to_predict and its features
    
    return Y_label, Y_norm, Y_encoder, external_feature

def feature_differencing(data, tp, pp, data_to_pred, n_features):
    
    Y_values = pd.DataFrame(data[data_to_pred])
    for i in range(tp):
        Y_values[tp - i] = Y_values[data_to_pred].shift(tp - i)            # shift the arrival_rate to history_length (tp) hours

    Y_values = Y_values.dropna()
    Y_values.columns = Y_values.columns.astype(str)
    
    Y_values = Y_values.values
    target = Y_values[:,0].copy()                             # history_length (tp, 168 hr) shifted
    Y_label = []
    Y_encoder = Y_values[:-pp,1:].copy()                      # Y_values[:,1] is the original data and the rest are shifted by 1-hr until tp-hr
    Y_encoder = Y_encoder.reshape(Y_encoder.shape[0],Y_encoder.shape[1],1)
    for i in range(len(target)-pp):
        row = target[i:i+pp]                                   # tp hr shifted
        Y_label.append(row)
        
    Y_label = np.array(Y_label)                               # starts from 168
    
    X_values = data.drop(data_to_pred, axis = 1).values                    # remove arrival_rate and keep only features
    X_reframed = series_to_supervised(X_values, tp, 1)                     # shift the each feature to history_length (tp) hours
    X_reframed = X_reframed.values


    # Get features outside the predicted label period
    external_feature_all = X_reframed[:,-n_features:].copy()                 # tp hr shifted Features, starts from 168
    external_feature_start = X_reframed[:,:n_features].copy()                # Features from the start, starts from 0

    diff_feature = external_feature_all - external_feature_start            # features differencing (same timeline with target samples, considering we know future feature data)
    external_feature = np.tile(diff_feature[:-pp,np.newaxis], (tp, 1))
    
    return Y_label, Y_encoder, external_feature

def data_V4(data, tp, pp, data_to_pred, n_features):
    
    Y_values = pd.DataFrame(data[data_to_pred])
    for i in range(tp):
        Y_values[tp - i] = Y_values[data_to_pred].shift(tp - i)            # shift the arrival_rate to history_length (tp) hours

    Y_values = Y_values.dropna()
    Y_values.columns = Y_values.columns.astype(str)
    
    Y_values = Y_values.values
    target_norm = Y_values[:,1].copy()                        # the original Y_values
    target = Y_values[:,0].copy()                             # history_length (tp, 168 hr) shifted
    
    Y_label = []
    Y_norm = []

    for i in range(len(Y_values)):
        Y_values[i,:] = Y_values[i,:] - Y_values[i,1]         # the shifted Y_values are substracted by the original Y_values (for input training samples, data differencing)
        
    Y_encoder_ = Y_values[:-pp,1:].copy()                      # Y_values[:,1] is the original data and the rest are shifted by 1-hr until tp-hr

    for i in range(len(target)-pp):
        row = target[i:i+pp]                                   # tp hr shifted
        row_norm = target_norm[i:i+pp]                         # the original Y_values
        Y_label.append(row)
        Y_norm.append(row_norm)
        
    Y_label = np.array(Y_label)                               # starts from 168
    Y_norm = np.array(Y_norm)                                 # starts from 0

    Y_label = Y_label - Y_norm                                # for target sample, data differencing
    
    X_values = data.drop(data_to_pred, axis = 1).values                    # remove arrival_rate and keep only features
    X_reframed = series_to_supervised(X_values, tp, 1)                     # shift the each feature to history_length (tp) hours
    X_reframed = X_reframed.values


    # Get features outside the predicted label period
    external_feature_all = X_reframed[:,-n_features:].copy()                 # tp hr shifted Features, starts from 168
    external_feature_start = X_reframed[:,:n_features].copy()                # Features from the start, starts from 0

    diff_feature = external_feature_all - external_feature_start            # features differencing (same timeline with target samples, considering we know future feature data)
    external_feature = np.tile(diff_feature[:-pp,np.newaxis], (tp, 1))

    features = []
    for i in range(len(X_values)-tp):                                       # features from the start for input training samples (features of historical input data)
        row_f = X_values[i:i+tp,:]
        features.append(row_f)
    features = np.array(features[:-pp])

    Y_encoder = np.concatenate((features, Y_encoder_[:, :, np.newaxis]), axis=2)       # combined historical (past 168) data_to_predict and its features
    
    return Y_label, Y_norm, Y_encoder, external_feature
