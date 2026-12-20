import torch
import torch.nn as nn
import torch.optim as optim
from data_and_model import get_dataloaders, FashionCNN

# ---------------------------------------------------------
# 1. TRAINING FUNCTION
# ---------------------------------------------------------
def train_model(model, train_loader, test_loader, epochs=5, learning_rate=0.001):
    """
    Trains the CNN model and evaluates accuracy on the test set.
    """
    # Define Loss Function and Optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=learning_rate)

    # Loop through all epochs
    for epoch in range(epochs):
        
        # =================================================
        # CRITICAL CHECKLIST ITEM: model.train()
        # Must be called before training!
        # =================================================
        model.train()
        
        running_loss = 0.0
        
        for batch_idx, (images, labels) in enumerate(train_loader):
            # 1. Clear old gradients from the last step
            optimizer.zero_grad()
            
            # 2. Forward pass: make predictions
            outputs = model(images)
            
            # 3. Calculate loss (how wrong the model is)
            loss = criterion(outputs, labels)
            
            # 4. Backward pass: calculate gradients
            loss.backward()
            
            # 5. Update model weights
            optimizer.step()
            
            running_loss += loss.item()

        avg_train_loss = running_loss / len(train_loader)

        # =================================================
        # CRITICAL CHECKLIST ITEM: model.eval()
        # Must be called before testing/validation!
        # =================================================
        model.eval()
        
        correct = 0
        total = 0
        
        # torch.no_grad() turns off gradient tracking to save memory and speed up testing
        with torch.no_grad():
            for images, labels in test_loader:
                outputs = model(images)
                
                # Get the predicted class (highest score)
                _, predicted = torch.max(outputs.data, 1)
                
                total += labels.size(0)
                correct += (predicted == labels).sum().item()

        accuracy = 100 * correct / total
        
        print(f"Epoch [{epoch+1}/{epochs}] | "
              f"Train Loss: {avg_train_loss:.4f} | "
              f"Test Accuracy: {accuracy:.2f}%")

    return accuracy


# ---------------------------------------------------------
# 2. QUICK TEST (Run this file directly to verify training works)
# ---------------------------------------------------------
if __name__ == "__main__":
    print("Testing Member B's training loop...")
    
    # Get data from Member A's file
    train_loader, test_loader = get_dataloaders(batch_size=64)
    
    # Create model from Member A's file
    model = FashionCNN()
    
    # Train for 3 epochs just to test speed and accuracy
    final_accuracy = train_model(
        model=model,
        train_loader=train_loader,
        test_loader=test_loader,
        epochs=3,
        learning_rate=0.001
    )
    
    print(f"Training test complete! Final Accuracy: {final_accuracy:.2f}%")