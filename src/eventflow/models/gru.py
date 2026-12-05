from torch import nn

from eventflow.models.sequence_net import add_backbone


@add_backbone("gru")
class GRUBackbone(nn.Module):
    # a plain stacked GRU. it reads events left to right, so it is causal by itself
    def __init__(self, d_model, hidden_size=256, num_layers=2, dropout=0.1):
        super().__init__()
        self.rnn = nn.GRU(d_model, hidden_size, num_layers, batch_first=True,
                          dropout=dropout if num_layers > 1 else 0.0)
        self.output_size = hidden_size

    def forward(self, x):
        out, _ = self.rnn(x)  # out = hidden state at every position
        return out
