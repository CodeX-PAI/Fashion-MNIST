# 👗 Fashion-MNIST Classifier (PyTorch + MLflow)

A Convolutional Neural Network (CNN) built in **PyTorch** that classifies images of clothing (t-shirts, sneakers, bags and more) from the **Fashion-MNIST** dataset. Experiments are tracked with **MLflow**, and a **Streamlit** dashboard lets you try the model and compare runs.

## 👥 Team CodeX

- Inshra Imran
- Maira Khan
- Sheema Awais

## ✨ Features

- CNN with 2 convolution layers, max pooling and 2 fully connected layers
- Automatic dataset download with `torchvision.datasets.FashionMNIST`
- Training loop with `model.train()` for training and `model.eval()` for testing
- MLflow logging of parameters, per-epoch metrics and the final model
- Streamlit dashboard to predict on test images or your own uploads and to compare MLflow runs

## 📁 Project Structure

```
.
├── data_and_model.py      # DataLoaders + FashionCNN model class
├── train_with_mlflow.py   # Training loop with MLflow tracking
├── train.py               # Training without MLflow
├── app.py                 # Streamlit dashboard
├── fashion_model.pth      # Saved trained weights (created after training)
├── requirements.txt       # Python dependencies
├── data/                  # Fashion-MNIST (auto-downloaded)
├── mlruns/, mlflow.db     # MLflow tracking data
└── sample_images/         # Sample images for testing the dashboard
```

## ⚙️ Installation

```bash
pip install -r requirements.txt
```

## 🚀 How to Run

**1. Train the model and log to MLflow**

```bash
python train_with_mlflow.py
```

This downloads the dataset, trains for 5 epochs, logs everything to MLflow and saves `fashion_model.pth`.

**2. Open the MLflow UI**

```bash
mlflow ui
```

Then open http://127.0.0.1:5000. If your runs are stored in `mlflow.db`, use:

```bash
mlflow ui --backend-store-uri sqlite:///mlflow.db
```

**3. Launch the dashboard**

```bash
streamlit run app.py
```

Then open http://localhost:8501.

## 🧠 Model Architecture

| Layer | Details |
|---|---|
| Conv1 | 1 → 16 filters, 3×3, padding 1, ReLU, MaxPool 2×2 (28×28 → 14×14) |
| Conv2 | 16 → 32 filters, 3×3, padding 1, ReLU, MaxPool 2×2 (14×14 → 7×7) |
| FC1 | 1568 → 128, ReLU |
| FC2 | 128 → 10 (class scores) |

## 🏋️ Training Details

| Setting | Value |
|---|---|
| Epochs | 5 |
| Batch size | 64 |
| Optimizer | Adam |
| Learning rate | 0.001 |
| Loss | CrossEntropyLoss |
| Normalization | mean 0.5, std 0.5 |

**`model.train()` vs `model.eval()`:** `model.train()` is called at the start of each epoch so the model is in training mode. `model.eval()` is called before testing so the model is in evaluation mode, and gradients are turned off with `torch.no_grad()`.

## 📊 MLflow Tracking

Each run logs:

- **Parameters:** epochs, learning_rate, batch_size, optimizer
- **Metrics (per epoch):** train_loss, test_accuracy
- **Final metric:** final_accuracy
- **Model:** the final trained model, logged as `fashion_model`

Best accuracy reached so far: **about 91%** on the test set.

## 🏷️ Classes

T-shirt/top, Trouser, Pullover, Dress, Coat, Sandal, Shirt, Sneaker, Bag, Ankle boot

## 🛠️ Tech Stack

Python • PyTorch • torchvision • MLflow • Streamlit • Pandas
