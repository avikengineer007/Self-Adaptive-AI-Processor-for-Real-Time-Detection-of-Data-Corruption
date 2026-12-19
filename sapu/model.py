"""SmallCNN model definition, training, saving/loading, and evaluation."""

from __future__ import annotations

import os
from typing import Callable, List, Optional, Tuple

import torch
import torch.nn as nn
from torch.utils.data import DataLoader


class SmallCNN(nn.Module):
    """Small CNN for 28x28 digit classification with explicit named layer sequence."""

    def __init__(self) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(1, 8, kernel_size=3, padding=1)
        self.relu1 = nn.ReLU()
        self.pool1 = nn.MaxPool2d(2)

        self.conv2 = nn.Conv2d(8, 16, kernel_size=3, padding=1)
        self.relu2 = nn.ReLU()
        self.pool2 = nn.MaxPool2d(2)
        self.flatten = nn.Flatten()

        self.fc1 = nn.Linear(784, 64)
        self.relu3 = nn.ReLU()

        self.fc2 = nn.Linear(64, 10)

    def _post_conv1(self, x: torch.Tensor) -> torch.Tensor:
        return self.pool1(self.relu1(x))

    def _post_conv2(self, x: torch.Tensor) -> torch.Tensor:
        return self.flatten(self.pool2(self.relu2(x)))

    def _post_fc1(self, x: torch.Tensor) -> torch.Tensor:
        return self.relu3(x)

    def get_named_layers(
        self,
    ) -> List[Tuple[str, nn.Module, Optional[Callable[[torch.Tensor], torch.Tensor]]]]:
        """Return ordered list of (layer_name, core_op, post_activation_fn)."""
        return [
            ("conv1", self.conv1, self._post_conv1),
            ("conv2", self.conv2, self._post_conv2),
            ("fc1", self.fc1, self._post_fc1),
            ("fc2", self.fc2, None),
        ]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass walking the ordered named layers."""
        for _, layer, post_fn in self.get_named_layers():
            x = layer(x)
            if post_fn is not None:
                x = post_fn(x)
        return x


def evaluate(
    model: nn.Module,
    loader: DataLoader,
    max_batches: Optional[int] = None,
    device: str = "cpu",
) -> float:
    """Evaluate classification accuracy in [0.0, 1.0]."""
    model.eval()
    correct = 0
    total = 0
    with torch.no_grad():
        for b_idx, (x, y) in enumerate(loader):
            if max_batches is not None and b_idx >= max_batches:
                break
            x = x.to(device)
            y = y.to(device)
            logits = model(x)
            preds = logits.argmax(dim=1)
            correct += int((preds == y).sum().item())
            total += int(y.size(0))
    return correct / total if total > 0 else 0.0


def load_or_train_model(
    train_loader: DataLoader,
    test_loader: DataLoader,
    checkpoint_path: str = "results/model.pt",
    epochs: int = 3,
    lr: float = 1e-3,
    device: str = "cpu",
    force_retrain: bool = False,
) -> Tuple[SmallCNN, float]:
    """Load model from checkpoint if present, otherwise train and save it."""
    model = SmallCNN().to(device)
    if os.path.exists(checkpoint_path) and not force_retrain:
        state = torch.load(checkpoint_path, map_location=device, weights_only=True)
        model.load_state_dict(state)
        acc = evaluate(model, test_loader, device=device)
        return model, acc

    os.makedirs(os.path.dirname(checkpoint_path) or ".", exist_ok=True)
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    criterion = nn.CrossEntropyLoss()

    for epoch in range(1, epochs + 1):
        model.train()
        running_loss = 0.0
        for x, y in train_loader:
            x = x.to(device)
            y = y.to(device)
            optimizer.zero_grad()
            logits = model(x)
            loss = criterion(logits, y)
            loss.backward()
            optimizer.step()
            running_loss += float(loss.item()) * x.size(0)
        train_loss = running_loss / len(train_loader.dataset)
        val_acc = evaluate(model, test_loader, device=device)
        print(f"Epoch {epoch}/{epochs} - loss: {train_loss:.4f}, test_acc: {val_acc*100:.2f}%")

    torch.save(model.state_dict(), checkpoint_path)
    final_acc = evaluate(model, test_loader, device=device)
    return model, final_acc
