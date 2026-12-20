import mlflow
import mlflow.pytorch
import torch
import torch.nn as nn
import torch.optim as optim
from data_and_model import get_dataloaders, FashionCNN


def main():
    # ---------------------------------------------------------
    # 1. SET EXPERIMENT NAME & PARAMETERS
    # ---------------------------------------------------------
    mlflow.set_experiment("Fashion-MNIST-Experiments")

    epochs = 5
    learning_rate = 0.001
    batch_size = 64

    # ---------------------------------------------------------
    # 2. START MLFLOW RUN
    # ---------------------------------------------------------
    with mlflow.start_run() as run:
        print(f"Starting MLflow Run ID: {run.info.run_id}")

        # Load Data (from Member A's file)
        train_loader, test_loader = get_dataloaders(batch_size=batch_size)

        # Initialize Model (from Member A's file)
        model = FashionCNN()

        # Define Loss and Optimizer
        criterion = nn.CrossEntropyLoss()
        optimizer = optim.Adam(model.parameters(), lr=learning_rate)

        # ---------------------------------------------------------
        # 3. LOG PARAMETERS TO MLFLOW
        # ---------------------------------------------------------
        mlflow.log_param("epochs", epochs)
        mlflow.log_param("learning_rate", learning_rate)
        mlflow.log_param("batch_size", batch_size)
        mlflow.log_param("optimizer", "Adam")

        # ---------------------------------------------------------
        # 4. TRAINING & LOGGING METRICS PER EPOCH
        # ---------------------------------------------------------
        accuracy = 0.0  # initialize so it's always defined

        for epoch in range(epochs):
            # CRITICAL: model.train()
            model.train()
            running_loss = 0.0

            for images, labels in train_loader:
                optimizer.zero_grad()
                outputs = model(images)
                loss = criterion(outputs, labels)
                loss.backward()
                optimizer.step()
                running_loss += loss.item()

            avg_train_loss = running_loss / len(train_loader)

            # CRITICAL: model.eval()
            model.eval()
            correct = 0
            total = 0
            with torch.no_grad():
                for images, labels in test_loader:
                    outputs = model(images)
                    _, predicted = torch.max(outputs.data, 1)
                    total += labels.size(0)
                    correct += (predicted == labels).sum().item()

            accuracy = 100 * correct / total

            # Log metrics for THIS epoch
            mlflow.log_metric("train_loss", avg_train_loss, step=epoch + 1)
            mlflow.log_metric("test_accuracy", accuracy, step=epoch + 1)

            print(
                f"Epoch [{epoch+1}/{epochs}] | Loss: {avg_train_loss:.4f} | Accuracy: {accuracy:.2f}%"
            )

        # ---------------------------------------------------------
        # 5. LOG FINAL METRICS & FINAL MODEL
        # ---------------------------------------------------------
        mlflow.log_metric("final_accuracy", accuracy)

        # FIX: provide input_example (required by pt2 format)
        input_example = torch.randn(1, 1, 28, 28)
        torch.save(model.state_dict(), "fashion_model.pth")
        mlflow.pytorch.log_model(model, "fashion_model", serialization_format="pickle")
        print("Successfully logged parameters, metrics, and the final model to MLflow!")


if __name__ == "__main__":
    main()
