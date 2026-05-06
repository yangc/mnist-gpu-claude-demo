import torch

# Device: use GPU if available, otherwise CPU
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# Training hyperparameters
BATCH_SIZE = 64
LEARNING_RATE = 0.001
NUM_EPOCHS = 5

# Paths
DATA_DIR = "data"
CHECKPOINT_DIR = "checkpoints"
MODEL_SAVE_PATH = "checkpoints/mnist_cnn.pth"
