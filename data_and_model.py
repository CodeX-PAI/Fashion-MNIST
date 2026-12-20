import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader
from torchvision import datasets, transforms

# ---------------------------------------------------------
# 1. DATA PREPARATION (DataLoader)
# ---------------------------------------------------------
def get_dataloaders(batch_size=64):
    """
    Downloads Fashion-MNIST and prepares the DataLoaders for training and testing.
    """
    # Convert images to PyTorch Tensors and normalize them (mean=0.5, std=0.5)
    transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,))
    ])

    # Download the training and test datasets
    train_dataset = datasets.FashionMNIST(
        root='./data', 
        train=True, 
        download=True, 
        transform=transform
    )
    
    test_dataset = datasets.FashionMNIST(
        root='./data', 
        train=False, 
        download=True, 
        transform=transform
    )

    # Wrap datasets in DataLoaders (groups data into batches and shuffles training data)
    train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True)
    test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False)

    return train_loader, test_loader


# ---------------------------------------------------------
# 2. NEURAL NETWORK ARCHITECTURE (CNN)
# ---------------------------------------------------------
class FashionCNN(nn.Module):
    """
    A simple Convolutional Neural Network (CNN) for Fashion-MNIST.
    Input: 1 channel (grayscale), 28x28 pixels
    Output: 10 classes (t-shirts, sneakers, bags, etc.)
    """
    def __init__(self):
        super(FashionCNN, self).__init__()
        
        # Convolutional Layer 1: takes 1 input channel, outputs 16 filters
        self.conv1 = nn.Conv2d(in_channels=1, out_channels=16, kernel_size=3, padding=1)
        
        # Convolutional Layer 2: takes 16 channels, outputs 32 filters
        self.conv2 = nn.Conv2d(in_channels=16, out_channels=32, kernel_size=3, padding=1)
        
        # Max Pooling layer reduces image size by half (28x28 -> 14x14 -> 7x7)
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        
        # Fully Connected (Linear) Layers
        # After two poolings, image is 7x7 and has 32 channels -> 32 * 7 * 7 = 1568
        self.fc1 = nn.Linear(32 * 7 * 7, 128)
        self.fc2 = nn.Linear(128, 10) # 10 clothing categories

    def forward(self, x):
        # Apply Conv1 -> ReLU activation -> Max Pool
        x = self.pool(F.relu(self.conv1(x)))
        
        # Apply Conv2 -> ReLU activation -> Max Pool
        x = self.pool(F.relu(self.conv2(x)))
        
        # Flatten the 2D image features into a 1D vector for the Linear layers
        x = x.view(-1, 32 * 7 * 7)
        
        # Apply Fully Connected layers
        x = F.relu(self.fc1(x))
        x = self.fc2(x) # Output raw scores (logits) for the 10 classes
        
        return x


# ---------------------------------------------------------
# 3. QUICK TEST (Run this file directly to verify it works)
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Testing Member A's code...")
    
    # 1. Test DataLoader
    train_loader, test_loader = get_dataloaders(batch_size=64)
    images, labels = next(iter(train_loader))
    print(f"Data loaded successfully! Batch shape: {images.shape}") 
    # Should print: torch.Size([64, 1, 28, 28])
    
    # 2. Test Model Architecture
    model = FashionCNN()
    output = model(images)
    print(f"Model works! Output shape: {output.shape}")
    # Should print: torch.Size([64, 10])