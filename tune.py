import mlflow
import optuna
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, random_split

from data_and_model import FashionCNN, get_dataloaders

TRIALS = 6
EPOCHS = 3


def objective(trial):
    lr = trial.suggest_float("learning_rate", 1e-4, 1e-2, log=True)
    batch_size = trial.suggest_categorical("batch_size", [32, 64, 128])
    torch.manual_seed(42)

    # Split the training data: 50,000 to train, 10,000 to validate.
    # The test set is not used for tuning.
    full_train = get_dataloaders()[0].dataset
    train_set, val_set = random_split(
        full_train, [50000, 10000], generator=torch.Generator().manual_seed(42)
    )
    train_loader = DataLoader(train_set, batch_size=batch_size, shuffle=True)
    val_loader = DataLoader(val_set, batch_size=256)

    model = FashionCNN()
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=lr)

    with mlflow.start_run(run_name=f"trial-{trial.number}", nested=True):
        mlflow.log_params({**trial.params, "epochs": EPOCHS, "optimizer": "Adam"})
        for epoch in range(EPOCHS):
            model.train()
            for images, labels in train_loader:
                optimizer.zero_grad()
                criterion(model(images), labels).backward()
                optimizer.step()

            model.eval()
            correct = 0
            with torch.no_grad():
                for images, labels in val_loader:
                    correct += (model(images).argmax(1) == labels).sum().item()
            accuracy = 100 * correct / len(val_set)
            mlflow.log_metric("val_accuracy", accuracy, step=epoch + 1)
            print(f"Trial {trial.number} | Epoch {epoch + 1} | Val accuracy {accuracy:.2f}%")
    return accuracy


if __name__ == "__main__":
    mlflow.set_tracking_uri("sqlite:///mlflow.db")
    # A separate experiment, so the dashboard's runs are not affected
    mlflow.set_experiment("Fashion-MNIST-Tuning")
    with mlflow.start_run(run_name="optuna-search"):
        study = optuna.create_study(
            direction="maximize", sampler=optuna.samplers.TPESampler(seed=42)
        )
        study.optimize(objective, n_trials=TRIALS)
        mlflow.log_params({f"best_{k}": v for k, v in study.best_params.items()})
        mlflow.log_metric("best_val_accuracy", study.best_value)
    print("Best settings:", study.best_params)
    print(f"Best validation accuracy: {study.best_value:.2f}%")



