import torch
import torch.nn as nn
import config
from model.transformer import Transformer
from data.dataset import get_dataloader

# Initialize Model
model = Transformer(
    config.VOCAB_SIZE, config.VOCAB_SIZE, 
    config.D_MODEL, config.NUM_HEADS, 
    config.NUM_LAYERS, config.D_FF
).to(config.DEVICE)

optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)
criterion = nn.CrossEntropyLoss(ignore_index=config.PAD_IDX)

# Get Data
train_loader = get_dataloader(num_samples=1000, seq_len=10, batch_size=config.BATCH_SIZE)

print(f"Starting training on {config.DEVICE}...")

model.train()
for epoch in range(config.EPOCHS):
    total_loss = 0
    for src, tgt_in, tgt_out in train_loader:
        optimizer.zero_grad()
        
        output = model(src, tgt_in)
        
        # Reshape for Loss: (Batch * Seq_Len, Vocab_Size)
        loss = criterion(output.view(-1, config.VOCAB_SIZE), tgt_out.view(-1))
        
        loss.backward()
        optimizer.step()
        total_loss += loss.item()
    
    if epoch % 10 == 0:
        print(f"Epoch {epoch} | Avg Loss: {total_loss/len(train_loader):.4f}")

torch.save(model.state_dict(), "transformer_mini.pth")