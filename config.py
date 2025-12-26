import torch

# Model Hyperparameters
D_MODEL = 128
NUM_HEADS = 4
NUM_LAYERS = 2
D_FF = 512
MAX_SEQ_LEN = 50
DROPOUT = 0.1

# Training Hyperparameters
BATCH_SIZE = 1
LEARNING_RATE = 1e-3
EPOCHS = 100
DEVICE = torch.device("cpu")

# Vocabulary
VOCAB_SIZE = 11  # 0: PAD, 1: SOS, 2: EOS, 3-10: Numbers
PAD_IDX = 0
SOS_IDX = 1
EOS_IDX = 2