import os
import sys

import torch

sys.path.insert(0, os.path.dirname(__file__))

import config
from src.dataset import get_dataloaders
from src.evaluate import evaluate
from src.model import MnistCNN
from src.train import train


def main():
    print(f"Using device: {config.DEVICE}")
    os.makedirs(config.CHECKPOINT_DIR, exist_ok=True)

    train_loader, test_loader = get_dataloaders()

    model = MnistCNN().to(config.DEVICE)
    optimizer = torch.optim.Adam(model.parameters(), lr=config.LEARNING_RATE)

    for epoch in range(1, config.NUM_EPOCHS + 1):
        print(f"\nEpoch {epoch}/{config.NUM_EPOCHS}")
        avg_loss = train(model, train_loader, optimizer)
        accuracy = evaluate(model, test_loader)
        print(f"  Avg Loss: {avg_loss:.4f}  |  Test Accuracy: {accuracy:.2f}%")

    torch.save(model.state_dict(), config.MODEL_SAVE_PATH)
    print(f"\nModel saved to {config.MODEL_SAVE_PATH}")


if __name__ == "__main__":
    main()
