import torch
import config
from model.transformer import Transformer

model = Transformer(config.VOCAB_SIZE, config.VOCAB_SIZE, config.D_MODEL, 
                    config.NUM_HEADS, config.NUM_LAYERS, config.D_FF)
model.load_state_dict(torch.load("transformer_mini.pth"))
model.eval()

def predict(input_seq):
    src = torch.tensor([input_seq])
    # Start with SOS token
    tgt = torch.tensor([[config.SOS_IDX]])
    
    for _ in range(len(input_seq)):
        output = model(src, tgt)
        next_token = output.argmax(dim=-1)[:, -1].item()
        tgt = torch.cat([tgt, torch.tensor([[next_token]])], dim=1)
        if next_token == config.EOS_IDX: break
    return tgt

print("Input: [3, 4, 5, 6, 7]")
print("Predicted Reverse:", predict([3, 4, 5, 6, 7]))