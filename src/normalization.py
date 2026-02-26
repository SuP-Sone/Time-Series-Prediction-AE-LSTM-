import numpy as np
from sklearn.preprocessing import MinMaxScaler, StandardScaler

class Normalizer:
    
    def __init__(self):
        self.scalers_value = {}
        self.scalers_data = {}

    def normalize_(self, data, method):
        if method == 'min_max':
            self.scalers_value = MinMaxScaler()
        elif method == 'standard':
            self.scalers_value = StandardScaler()
        elif method == 'log10':
            return np.log10(data)
        else:
            raise ValueError('Method not recognized. Must be one of [\'min_max\', \'standard\', \'log10\'].')
        
        return self.scalers_value.fit_transform(data)

    def normalize_data(self, data, method):
        if method == 'min_max':
            self.scalers_data = MinMaxScaler()
        elif method == 'standard':
            self.scalers_data = StandardScaler()
        elif method == 'log10':
            return np.log10(data)
        else:
            raise ValueError('Method not recognized. Must be one of [\'min_max\', \'standard\', \'log10\'].')

        return self.scalers_data.fit_transform(data)

    def de_normalize(self, data, method):
        if method in ['min_max','standard']:
            return self.scalers_value.inverse_transform(data)
        elif method == 'log10':
            return np.power(10, data)
        else:
            raise ValueError('Method not recognized. Must be one of [\'min_max\', \'standard\', \'log10\'].')

    def de_normalize_data(self, data, method):
        if method in ['min_max','standard']:
            return self.scalers_data.inverse_transform(data)
        elif method == 'log10':
            return np.power(10, data)
        else:
            raise ValueError('Method not recognized. Must be one of [\'min_max\', \'standard\', \'log10\'].')

