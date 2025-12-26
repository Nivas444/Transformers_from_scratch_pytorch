import torch
from torch.utils.data import Dataset, DataLoader
import random
import config

class ReverseDataset(Dataset):
    def __init__(self, num_samples, seq_len, vocab_size):
        self.num_samples = num_samples
        self.seq_len = seq_len
        self.vocab_size = vocab_size

    def __len__(self):
        return self.num_samples

    def __getitem__(self, idx):
        # Generate random integers between 3 and vocab_size-1 
        # (0, 1, 2 are reserved for PAD, SOS, EOS)
        src = torch.randint(3, self.vocab_size, (self.seq_len,))
        
        # Target output is the reverse of source
        tgt_out = torch.flip(src, dims=[0])
        
        # Add EOS to the output target
        tgt_out = torch.cat([tgt_out, torch.tensor([config.EOS_IDX])])
        
        # Target input (for teacher forcing) starts with SOS
        tgt_in = torch.cat([torch.tensor([config.SOS_IDX]), tgt_out[:-1]])
        
        return src, tgt_in, tgt_out

def get_dataloader(num_samples, seq_len, batch_size):
    dataset = ReverseDataset(num_samples, seq_len, config.VOCAB_SIZE)
    return DataLoader(dataset, batch_size=batch_size, shuffle=True)