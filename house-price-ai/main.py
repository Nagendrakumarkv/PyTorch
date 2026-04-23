import torch
import torch.nn as nn
import torch.optim as optim

# Data
x = torch.tensor([
    [1000, 2],
    [1500, 3],
    [2000, 4],
    [2500, 4]
], dtype=torch.float32)

y = torch.tensor([
    [50],
    [75],
    [100],
    [120]
], dtype=torch.float32)

# ✅ Normalize
x = x / 1000.0
y = y / 100.0

# Model
model = nn.Linear(2, 1)

loss_fn = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

# Training
for epoch in range(2000):
    y_pred = model(x)
    loss = loss_fn(y_pred, y)

    if torch.isnan(loss):
        print("NaN detected!")
        break

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 200 == 0:
        print(f"Epoch {epoch}, Loss: {loss.item()}")

# Test
test = torch.tensor([[1800, 3]], dtype=torch.float32)
test = test / 1000.0  # normalize

pred = model(test) * 100.0  # denormalize
print("Predicted Price:", pred.item())