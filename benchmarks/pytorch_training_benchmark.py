import torch
import torch.nn as nn
import torch.optim as optim
import time

# Simulated data (reduced for speed)
batch_size = 100
input_size = 1000
output_size = 100
num_samples = 1000

X = torch.randn(num_samples, input_size)
y = torch.randint(0, output_size, (num_samples,))

model = nn.Linear(input_size, output_size)
optimizer = optim.SGD(model.parameters(), lr=0.01)
criterion = nn.MSELoss()

# One-hot y
y_float = torch.zeros(num_samples, output_size)
y_float.scatter_(1, y.unsqueeze(1), 1.0)

start = time.time()

for epoch in range(5):
    epoch_loss = 0.0
    for i in range(0, num_samples, batch_size):
        X_batch = X[i:i+batch_size]
        y_batch = y_float[i:i+batch_size]

        optimizer.zero_grad()
        output = model(X_batch)
        loss = criterion(output, y_batch)
        loss.backward()
        optimizer.step()

        epoch_loss += loss.item()

    print(f"Epoch {epoch} loss: {epoch_loss / (num_samples // batch_size)}")

end = time.time()
print(f"PyTorch training time: {end - start} s")