import torch
import torch.nn as nn
import torch.optim as optim
import pandas as pd

# Load CSV
data = pd.read_csv("data.csv")

# Features & target
X = data[['size', 'bedrooms']].values
y = data[['price']].values

# Convert to tensor
X = torch.tensor(X, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)

# -------------------------
# ✅ Normalize (VERY IMPORTANT)
# -------------------------
X_mean = X.mean(dim=0)
X_std = X.std(dim=0)

y_mean = y.mean()
y_std = y.std()

X = (X - X_mean) / X_std
y = (y - y_mean) / y_std

# -------------------------
# 🧠 Neural Network Model
# -------------------------
class HousePriceModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.model = nn.Sequential(
            nn.Linear(2, 8),
            nn.ReLU(),
            nn.Linear(8, 4),
            nn.ReLU(),
            nn.Linear(4, 1)
        )

    def forward(self, x):
        return self.model(x)

model = HousePriceModel()

# Loss & optimizer
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

# -------------------------
# 🚀 Training
# -------------------------
for epoch in range(1000):
    y_pred = model(X)
    loss = loss_fn(y_pred, y)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

# -------------------------
# 💾 Save Model
# -------------------------
torch.save({
    'model_state': model.state_dict(),
    'X_mean': X_mean,
    'X_std': X_std,
    'y_mean': y_mean,
    'y_std': y_std
}, "house_model.pth")

print("Model saved successfully!")

# -------------------------
# 🔮 Test Prediction
# -------------------------
test = torch.tensor([[2800, 4]], dtype=torch.float32)

# Normalize input
test = (test - X_mean) / X_std

# Predict
pred = model(test)

# Denormalize output
pred = pred * y_std + y_mean

print("Predicted Price:", pred.item())