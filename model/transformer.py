import torch
import torch.nn as nn
from .encoder import EncoderLayer
from .decoder import DecoderLayer
from .positional_encoding import PositionalEncoding

class Transformer(nn.Module):
    def __init__(self, src_vocab_size, tgt_vocab_size, d_model, num_heads, num_layers, d_ff):
        super().__init__()
        self.encoder_emb = nn.Embedding(src_vocab_size, d_model)
        self.decoder_emb = nn.Embedding(tgt_vocab_size, d_model)
        self.pos_enc = PositionalEncoding(d_model)
        
        self.encoder = nn.ModuleList([EncoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])
        self.decoder = nn.ModuleList([DecoderLayer(d_model, num_heads, d_ff) for _ in range(num_layers)])
        self.fc_out = nn.Linear(d_model, tgt_vocab_size)

    def make_masks(self, src, tgt):
        src_mask = (src != 0).unsqueeze(1).unsqueeze(2)
        tgt_pad_mask = (tgt != 0).unsqueeze(1).unsqueeze(2)
        tgt_len = tgt.size(1)
        look_ahead_mask = torch.tril(torch.ones((tgt_len, tgt_len))).bool()
        tgt_mask = tgt_pad_mask & look_ahead_mask
        return src_mask, tgt_mask

    def forward(self, src, tgt):
        src_mask, tgt_mask = self.make_masks(src, tgt)
        enc_out = self.pos_enc(self.encoder_emb(src))
        for layer in self.encoder:
            enc_out = layer(enc_out, src_mask)
            
        dec_out = self.pos_enc(self.decoder_emb(tgt))
        for layer in self.decoder:
            dec_out = layer(dec_out, enc_out, src_mask, tgt_mask)
            
        return self.fc_out(dec_out)