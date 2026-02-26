import torch
import torch.nn as nn
import torch.nn.functional as F
import variational_dropout

class Encoder(nn.Module):
    def __init__(self, n_in, dp):
        super(Encoder, self).__init__()
        self.model = nn.ModuleDict({
            'lstm1': variational_dropout.LSTM( n_in, 64,
                                              dropouti=0.,
                                              dropoutw=0.,
                                              dropouto=dp),
            # 'lstm2': variational_dropout.LSTM( 64, 32,
            #                                   dropouti=0.,
            #                                   dropoutw=0.,
            #                                   dropouto=dp),
            'lstm3': variational_dropout.LSTM( 64,  1,
                                              dropouti=0.,
                                              dropoutw=0.,
                                              dropouto=dp),
        })
        
    
    def forward(self, x):
        x, _ = self.model['lstm1'](x)
        #x, _ = self.model['lstm2'](x)
        x, _ = self.model['lstm3'](x)
        return x


class Decoder(nn.Module):
    def __init__(self, dp):
        super(Decoder, self).__init__()
        self.model = nn.ModuleDict({
            'lstm1': variational_dropout.LSTM(  1, 64,
                                              dropouti=0.,
                                              dropoutw=0.,
                                              dropouto=dp),
            # 'lstm2': variational_dropout.LSTM( 32, 64,
            #                                   dropouti=0.,
            #                                   dropoutw=0.,
            #                                   dropouto=dp),
            'lstm3': variational_dropout.LSTM(64, 1,
                                              dropouti=0.,
                                              dropoutw=0.,
                                              dropouto=dp),
        })
    
    def forward(self, x):
        x, _ = self.model['lstm1'](x)
        #x, _ = self.model['lstm2'](x)
        x, _ = self.model['lstm3'](x)
        return x


class VAutoencoder(nn.Module):
    def __init__(self, n_in, f_in, dp):
        super(VAutoencoder, self).__init__()
        self.encoder = Encoder(n_in, dp)
        self.decoder = Decoder(dp)
        self.fc1 = nn.Linear(f_in,128)   #192 = 168 + 24, history_length + target_length
        self.fc2 = nn.Linear(128,24)

    
    def forward(self, x):
        out = self.encoder(x)
        out = torch.cat((out, x[:,-24:,-1:]), dim=1)
        out = self.decoder(out)
        out = self.fc1(out.view(-1,out.size(1)))
        out = self.fc2(out)

        return out
    
