"""
Deep learning obstruction classifier using PyTorch.
Refines motion-vector masks with learned features.
"""

import numpy as np

try:
    import torch
    import torch.nn as nn
    import torchvision.transforms as T
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False


class ObstructionCNN(nn.Module):
    """Lightweight CNN to classify image patches as obstruction or background."""

    def __init__(self):
        super().__init__()
        self.features = nn.Sequential(
            nn.Conv2d(3, 32, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1), nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(64, 128, kernel_size=3, padding=1), nn.ReLU(),
        )
        self.classifier = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(128, 2)
        )

    def forward(self, x):
        return self.classifier(self.features(x))


class ObstructionDetector:
    def __init__(self, model_path: str = None):
        if not TORCH_AVAILABLE:
            self.model = None
            return

        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = ObstructionCNN().to(self.device)
        if model_path:
            self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.eval()
        self.transform = T.Compose([T.ToTensor(), T.Normalize([0.5]*3, [0.5]*3)])

    def predict(self, frame: np.ndarray) -> np.ndarray:
        """Returns an obstruction mask (255 = obstruction) for the given frame."""
        if self.model is None:
            return np.zeros(frame.shape[:2], dtype=np.uint8)

        h, w = frame.shape[:2]
        mask = np.zeros((h, w), dtype=np.uint8)

        # Slide a 64x64 window across the frame
        patch_size = 64
        with torch.no_grad():
            for y in range(0, h - patch_size, patch_size // 2):
                for x in range(0, w - patch_size, patch_size // 2):
                    patch = frame[y:y+patch_size, x:x+patch_size]
                    tensor = self.transform(patch).unsqueeze(0).to(self.device)
                    logits = self.model(tensor)
                    pred = torch.argmax(logits, dim=1).item()
                    if pred == 1:  # obstruction class
                        mask[y:y+patch_size, x:x+patch_size] = 255

        return mask
