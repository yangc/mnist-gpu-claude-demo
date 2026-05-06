import torch
import torch.nn as nn

import config


def train(model, train_loader, optimizer):
    model.train()
    criterion = nn.CrossEntropyLoss()
    total_loss = 0

    for batch_idx, (images, labels) in enumerate(train_loader):
        # Move data to GPU (or CPU if no GPU)
        images, labels = images.to(config.DEVICE), labels.to(config.DEVICE)

        optimizer.zero_grad()
        outputs = model(images)
        loss = criterion(outputs, labels)
        loss.backward()
        optimizer.step()

        total_loss += loss.item()

        if (batch_idx + 1) % 200 == 0:
            avg_loss = total_loss / (batch_idx + 1)
            print(f"  Step [{batch_idx + 1}/{len(train_loader)}]  Loss: {avg_loss:.4f}")

    return total_loss / len(train_loader)
