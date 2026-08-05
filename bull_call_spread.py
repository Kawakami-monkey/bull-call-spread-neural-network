"""
Financially constrained neural networks for bull call spread pricing.

This project compares unconstrained, regularized, and structurally constrained
neural networks using Black-Scholes prices and Greeks as benchmarks.
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

import torch
import torch.nn as nn
import torch.optim as optim

from pricing import (
    black_scholes_call,
    bull_call_spread,
    black_scholes_delta,
    black_scholes_gamma,
    bull_call_delta,
    bull_call_gamma,
)

np.random.seed(42)
torch.manual_seed(42)


# sanity check
### Black-Scholes sanity check
### Verify the implementation using S = K = 100, r = 5%, T = 1, sigma = 20%.

S = 100
K = 100
r = 0.05
T = 1
sigma = 0.2
d1 = (np.log(S / K) + (r + 0.5 * sigma**2) * T) / (sigma * np.sqrt(T))
d2 = d1 - sigma * np.sqrt(T)
print(d1)
print(d2)


price = black_scholes_call(100, 100, 0.05, 1, 0.2)
print(price)

K1 = 100
K2 = 130

spread_price = bull_call_spread(100, 100, 130, 0.05, 1, 0.2)
print(spread_price)

S_values = np.linspace(0.001, 300, 300)
spread_values = bull_call_spread(S_values, 100, 130, 0.05, 1, 0.2)
plt.figure(figsize=(10, 6))
plt.plot(S_values, spread_values)
plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")
plt.title("Black-Scholes Bull Call Spread")
plt.grid(True)
plt.show()

training_number = 50
testing_number = 300

lb = 0.001
ub = 300

train_S = np.linspace(lb, ub, training_number)

step = (ub - lb) / testing_number
test_S = np.linspace(lb + step / 2, ub - step / 2, testing_number)

train_y = bull_call_spread(train_S, K1, K2, r, T, sigma)
test_y = bull_call_spread(test_S, K1, K2, r, T, sigma)

# normalize + transfer to  PyTorch tensor
train_x_np = (train_S - lb) / (ub - lb)
test_x_np = (test_S - lb) / (ub - lb)

train_x_np = train_x_np.reshape(-1, 1)
test_x_np = test_x_np.reshape(-1, 1)

train_y_np = train_y.reshape(-1, 1)
test_y_np = test_y.reshape(-1, 1)

train_x = torch.tensor(train_x_np, dtype=torch.float32)
test_x = torch.tensor(test_x_np, dtype=torch.float32)

train_y_tensor = torch.tensor(train_y_np, dtype=torch.float32)
test_y_tensor = torch.tensor(test_y_np, dtype=torch.float32)

# A0：unconstrained neural network (NN without constraints of financial property)
# RELU function
class BaselineNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 50),
            nn.ReLU(),
            nn.Linear(50, 50),
            nn.ReLU(),
            nn.Linear(50, 1)
        )

    def forward(self, x):
        return self.net(x)
model_a0 = BaselineNN()
print(model_a0)

#number of parameters
total_params = sum(p.numel() for p in model_a0.parameters() if p.requires_grad)
print(total_params)

#start training model

# 1. Def loss and optimizer
loss_fn = nn.MSELoss()
optimizer = optim.Adam(model_a0.parameters(), lr=0.001)

#2. full-batch training,  forward→calculate MSE→ clear gradient → backward → update
n_epochs = 5000

for epoch in range(n_epochs):
    y_pred = model_a0(train_x)

    loss = loss_fn(y_pred, train_y_tensor)

    optimizer.zero_grad()
    loss.backward()
    optimizer.step()

    if epoch % 500 == 0:
        print(epoch, loss.item())

# check whether follow financial property
#test prediction
with torch.no_grad():
    test_pred_a0 = model_a0(test_x).numpy()

# plot graph
plt.figure(figsize=(10, 6))

plt.plot(test_S, test_y_np, label="Black-Scholes Truth")
plt.plot(test_S, test_pred_a0, label="A0 Prediction")

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")
plt.title("A0: Unconstrained Neural Network")
plt.legend()
plt.grid(True)
plt.show()

print("Minimum predicted price:", test_pred_a0.min())
print("Maximum predicted price:", test_pred_a0.max())

# Although the price fit is visually good, negative prices and negative-Delta
# regions may still occur. The unconstrained model does not enforce financial structure.
#check monocity
#check whether have decrease interval 

pred_flat = test_pred_a0.flatten()

price_diff = np.diff(pred_flat)

print("Minimum price change:", price_diff.min())
print("Number of decreasing steps:", np.sum(price_diff < 0))

# we get the problem, price < 0 and some intervals have delta < 0
#price fit seems good != structure is good

#compare delta

delta_a0 = np.diff(pred_flat) / np.diff(test_S)

true_flat = test_y_np.flatten()
delta_true = np.diff(true_flat) / np.diff(test_S)

S_mid = (test_S[:-1] + test_S[1:]) / 2

# plot graph
plt.figure(figsize=(10, 6))

plt.plot(S_mid, delta_true, label="True Delta")
plt.plot(S_mid, delta_a0, label="A0 Delta")

plt.xlabel("Stock Price S")
plt.ylabel("Delta")
plt.title("A0 Delta Comparison")
plt.legend()
plt.grid(True)

plt.show()

print("Minimum A0 Delta:", delta_a0.min())
print("Maximum A0 Delta:", delta_a0.max())

### Interpretation（graph above）

## **Observation**
## - Price fit is visually close.
##- Delta is not smooth.
##- Small negative Delta appears.
##- Peak Delta is underestimated.

## **Reason**
## - ReLU produces a piecewise-linear price function.
## - Therefore, its derivative is piecewise constant.

## **Conclusion**
## - A0 has low pricing error but poor Greek quality.

# gamma compare
gamma_a0 = np.diff(delta_a0) / np.diff(S_mid)
gamma_true = np.diff(delta_true) / np.diff(S_mid)

S_gamma = (S_mid[:-1] + S_mid[1:]) / 2

plt.figure(figsize=(10, 6))

plt.plot(S_gamma, gamma_true, label="BS Gamma (Finite Difference)")
plt.plot(S_gamma, gamma_a0, label="A0 Gamma")

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")
plt.title("A0 Gamma Comparison")
plt.legend()
plt.grid(True)

plt.show()

print("Minimum A0 Gamma:", gamma_a0.min())
print("Maximum A0 Gamma:", gamma_a0.max())

"""### A0 Gamma Notes

**Observation**
- True Gamma is smooth and changes sign gradually.
- A0 Gamma is almost zero over large regions.
- Large positive and negative spikes appear near ReLU breakpoints.
- A0 Gamma range is roughly [-0.136, 0.265], much larger than the true Gamma scale.

**Reason**
- ReLU produces a piecewise-linear price function.
- Therefore Delta is piecewise constant.
- Gamma is near zero between breakpoints and unstable around the breakpoints.

**Conclusion**
- A0 achieves a good price fit but produces unreliable second-order Greeks.
- Low pricing MSE is not sufficient for a derivatives-pricing model.
"""

# sort the table of A0
a0_price_mse = np.mean((test_pred_a0.flatten() - test_y_np.flatten())**2)
print("A0 Price MSE:", a0_price_mse)

a0_min_price = test_pred_a0.min()
a0_max_price = test_pred_a0.max()

a0_min_delta = delta_a0.min()
a0_max_delta = delta_a0.max()

a0_min_gamma = gamma_a0.min()
a0_max_gamma = gamma_a0.max()

a0_decreasing_steps = np.sum(np.diff(test_pred_a0.flatten()) < 0)

print("A0 Evaluation Summary")
print("---------------------")
print("Price MSE:", a0_price_mse)
print("Min Price:", a0_min_price)
print("Max Price:", a0_max_price)
print("Decreasing Steps:", a0_decreasing_steps)
print("Min Delta:", a0_min_delta)
print("Max Delta:", a0_max_delta)
print("Min Gamma:", a0_min_gamma)
print("Max Gamma:", a0_max_gamma)

theoretical_upper_bound = (K2 - K1) * np.exp(-r * T)
print("Theoretical Upper Bound:", theoretical_upper_bound)

# next step A1
# take softplus as fnn function
class SmoothNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 50),
            nn.Softplus(),
            nn.Linear(50, 50),
            nn.Softplus(),
            nn.Linear(50, 1)
        )

    def forward(self, x):
        return self.net(x)
model_a1 = SmoothNN()
print(model_a1)

loss_fn = nn.MSELoss()
optimizer_a1 = optim.Adam(model_a1.parameters(), lr=0.001)

n_epochs = 5000

for epoch in range(n_epochs):
    y_pred = model_a1(train_x)

    loss = loss_fn(y_pred, train_y_tensor)

    optimizer_a1.zero_grad()
    loss.backward()
    optimizer_a1.step()

    if epoch % 500 == 0:
        print(epoch, loss.item())

# Softplus converges more slowly than ReLU in this experiment.

#converges too slow continue training

for epoch in range(5000, 20000):
    y_pred = model_a1(train_x)
    loss = loss_fn(y_pred, train_y_tensor)

    optimizer_a1.zero_grad()
    loss.backward()
    optimizer_a1.step()

    if epoch % 1000 == 0:
        print(epoch, loss.item())

#after training start predicting
with torch.no_grad():
    test_pred_a1 = model_a1(test_x).numpy()
plt.figure(figsize=(10, 6))

plt.plot(test_S, test_y_np, label="Black-Scholes Truth")
plt.plot(test_S, test_pred_a1, label="A1 Prediction")

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")
plt.title("A1: Smooth Neural Network")
plt.legend()
plt.grid(True)

plt.show()

print("Minimum predicted price:", test_pred_a1.min())
print("Maximum predicted price:", test_pred_a1.max())

pred_flat_a1 = test_pred_a1.flatten()
price_diff_a1 = np.diff(pred_flat_a1)

print("Minimum price change:", price_diff_a1.min())
print("Number of decreasing steps:", np.sum(price_diff_a1 < 0))

"""Though model fits well, the min value small than 0，also many intervals have delta < 0

# Still not follow financial property

# Softplus removes the kinks introduced by ReLU and provides a smooth
# activation function. However, smoothness alone does not guarantee
# accurate Greeks or financial consistency.

"""

# plot graph of A1 Delta and Gamma
delta_a1 = np.diff(pred_flat_a1) / np.diff(test_S)
gamma_a1 = np.diff(delta_a1) / np.diff(S_mid)

plt.figure(figsize=(10, 6))

plt.plot(S_mid, delta_true, label="BS Delta (Finite Difference)")
plt.plot(S_mid, delta_a1, label="A1 Delta")

plt.xlabel("Stock Price S")
plt.ylabel("Delta")
plt.title("A1 Delta Comparison")
plt.legend()
plt.grid(True)

plt.show()

plt.figure(figsize=(10, 6))

plt.plot(S_gamma, gamma_true, label="BS Gamma (Finite Difference)")
plt.plot(S_gamma, gamma_a1, label="A1 Gamma")

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")
plt.title("A1 Gamma Comparison")
plt.legend()
plt.grid(True)

plt.show()

print("Min A1 Delta:", delta_a1.min())
print("Max A1 Delta:", delta_a1.max())

print("Min A1 Gamma:", gamma_a1.min())
print("Max A1 Gamma:", gamma_a1.max())

"""# Controlled Experiments

The previous A0 and A1 experiments are exploratory studies.

A0 demonstrates the Greek instability caused by ReLU.
A1 demonstrates that smooth activation improves Greeks but does not
guarantee financial consistency.

The following experiments use a controlled and reproducible setup.

# Controlled Experiments
"""

# build analytical Greeks benchmark

print(black_scholes_delta(100, 100, 0.05, 1, 0.2))

print(bull_call_delta(100, 100, 130, 0.05, 1, 0.2))

# analytical Gamma benchmark

print("Call Gamma K1:", black_scholes_gamma(100, 100, 0.05, 1, 0.2))
print("Call Gamma K2:", black_scholes_gamma(100, 130, 0.05, 1, 0.2))
print("Bull Call Gamma:", bull_call_gamma(100, 100, 130, 0.05, 1, 0.2))

"""## 1. Overfitting Experiment

Compare a small and a highly overparameterized neural network using sparse,
slightly noisy training quotes.

Both models use Tanh so that model capacity, rather than activation
smoothness, is the main experimental difference.

Evaluation is performed against the clean Black-Scholes bull call spread.
"""

# ============================================================
# CONTROLLED OVERFITTING STRESS TEST
# Small NN vs Large NN
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

# ------------------------------------------------------------
# 1. Sparse noisy training data
# ------------------------------------------------------------

of_training_number = 15
of_testing_number = 500

of_train_S = np.linspace(
    lb,
    ub,
    of_training_number
)

# clean BS values
of_train_y_clean = bull_call_spread(
    of_train_S,
    K1,
    K2,
    r,
    T,
    sigma
)

# stronger observation noise
noise_std = 0.60

noise = np.random.normal(
    0.0,
    noise_std,
    of_training_number
)

of_train_y_noisy = (
    of_train_y_clean + noise
)

# clean dense test set
of_test_S = np.linspace(
    lb,
    ub,
    of_testing_number
)

of_test_y = bull_call_spread(
    of_test_S,
    K1,
    K2,
    r,
    T,
    sigma
)

# ------------------------------------------------------------
# 2. Normalize
# ------------------------------------------------------------

of_train_x_np = (
    (of_train_S - lb) / (ub - lb)
).reshape(-1, 1)

of_test_x_np = (
    (of_test_S - lb) / (ub - lb)
).reshape(-1, 1)

of_train_x = torch.tensor(
    of_train_x_np,
    dtype=torch.float32
)

of_test_x = torch.tensor(
    of_test_x_np,
    dtype=torch.float32
)

of_train_y_tensor = torch.tensor(
    of_train_y_noisy.reshape(-1, 1),
    dtype=torch.float32
)

# ------------------------------------------------------------
# 3. Models
# Same activation, different capacity
# ------------------------------------------------------------

class SmallOverfitNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 16),
            nn.Tanh(),
            nn.Linear(16, 16),
            nn.Tanh(),
            nn.Linear(16, 1)
        )

    def forward(self, x):
        return self.net(x)


class LargeOverfitNN(nn.Module):
    def __init__(self):
        super().__init__()

        self.net = nn.Sequential(
            nn.Linear(1, 128),
            nn.Tanh(),

            nn.Linear(128, 128),
            nn.Tanh(),

            nn.Linear(128, 128),
            nn.Tanh(),

            nn.Linear(128, 1)
        )

    def forward(self, x):
        return self.net(x)


torch.manual_seed(42)
small_model = SmallOverfitNN()

torch.manual_seed(42)
large_model = LargeOverfitNN()

small_params = sum(
    p.numel()
    for p in small_model.parameters()
    if p.requires_grad
)

large_params = sum(
    p.numel()
    for p in large_model.parameters()
    if p.requires_grad
)

print("Training samples:", of_training_number)
print("Small model parameters:", small_params)
print("Large model parameters:", large_params)

# ------------------------------------------------------------
# 4. Training function
# ------------------------------------------------------------

def train_overfit_model(
    model,
    x,
    y,
    epochs=10000,
    lr=0.003
):

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr
    )

    loss_fn = nn.MSELoss()

    for epoch in range(epochs):

        pred = model(x)
        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

    return model


# ------------------------------------------------------------
# 5. Train
# ------------------------------------------------------------

small_model = train_overfit_model(
    small_model,
    of_train_x,
    of_train_y_tensor
)

large_model = train_overfit_model(
    large_model,
    of_train_x,
    of_train_y_tensor
)

# ------------------------------------------------------------
# 6. Predictions
# ------------------------------------------------------------

with torch.no_grad():

    small_train_pred = (
        small_model(of_train_x)
        .numpy()
        .flatten()
    )

    large_train_pred = (
        large_model(of_train_x)
        .numpy()
        .flatten()
    )

    small_test_pred = (
        small_model(of_test_x)
        .numpy()
        .flatten()
    )

    large_test_pred = (
        large_model(of_test_x)
        .numpy()
        .flatten()
    )

# ------------------------------------------------------------
# 7. MSE
# ------------------------------------------------------------

small_train_mse = np.mean(
    (small_train_pred - of_train_y_noisy)**2
)

large_train_mse = np.mean(
    (large_train_pred - of_train_y_noisy)**2
)

small_test_mse = np.mean(
    (small_test_pred - of_test_y)**2
)

large_test_mse = np.mean(
    (large_test_pred - of_test_y)**2
)

print("\nOVERFITTING RESULTS")
print("-------------------")

print("Small Train MSE:", small_train_mse)
print("Small Test MSE :", small_test_mse)

print()

print("Large Train MSE:", large_train_mse)
print("Large Test MSE :", large_test_mse)

# ------------------------------------------------------------
# 8. Plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    of_test_y,
    label="Clean Black-Scholes Truth"
)

plt.scatter(
    of_train_S,
    of_train_y_noisy,
    label="Noisy Training Quotes",
    s=40
)

plt.plot(
    of_test_S,
    small_test_pred,
    label="Small NN"
)

plt.plot(
    of_test_S,
    large_test_pred,
    label="Large NN"
)

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")

plt.title(
    "Controlled Overfitting Stress Test"
)

plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# OVERFITTING: DELTA AND GAMMA COMPARISON
# ============================================================

# ------------------------------------------------------------
# 1. Analytical Black-Scholes Greeks
# ------------------------------------------------------------

true_delta_of = bull_call_delta(
    of_test_S,
    K1,
    K2,
    r,
    T,
    sigma
)

true_gamma_of = bull_call_gamma(
    of_test_S,
    K1,
    K2,
    r,
    T,
    sigma
)


# ------------------------------------------------------------
# 2. Compute NN Greeks using autograd
# ------------------------------------------------------------

def model_greeks(model, S_values, lb, ub):

    x_np = (
        (S_values - lb) / (ub - lb)
    ).reshape(-1, 1)

    x = torch.tensor(
        x_np,
        dtype=torch.float32,
        requires_grad=True
    )

    price = model(x)

    # dV/dx
    dV_dx = torch.autograd.grad(
        outputs=price,
        inputs=x,
        grad_outputs=torch.ones_like(price),
        create_graph=True
    )[0]

    # d²V/dx²
    d2V_dx2 = torch.autograd.grad(
        outputs=dV_dx,
        inputs=x,
        grad_outputs=torch.ones_like(dV_dx),
        create_graph=False
    )[0]

    # x = (S - lb)/(ub - lb)
    # chain rule:
    # dV/dS = dV/dx * dx/dS
    delta = dV_dx / (ub - lb)

    # d²V/dS² = d²V/dx² * (dx/dS)²
    gamma = d2V_dx2 / (ub - lb)**2

    return (
        delta.detach().numpy().flatten(),
        gamma.detach().numpy().flatten()
    )


small_delta, small_gamma = model_greeks(
    small_model,
    of_test_S,
    lb,
    ub
)

large_delta, large_gamma = model_greeks(
    large_model,
    of_test_S,
    lb,
    ub
)


# ------------------------------------------------------------
# 3. Greek MSE
# ------------------------------------------------------------

small_delta_mse = np.mean(
    (small_delta - true_delta_of)**2
)

large_delta_mse = np.mean(
    (large_delta - true_delta_of)**2
)

small_gamma_mse = np.mean(
    (small_gamma - true_gamma_of)**2
)

large_gamma_mse = np.mean(
    (large_gamma - true_gamma_of)**2
)


print("GREEK ERROR RESULTS")
print("-------------------")

print("Small Delta MSE:", small_delta_mse)
print("Large Delta MSE:", large_delta_mse)

print()

print("Small Gamma MSE:", small_gamma_mse)
print("Large Gamma MSE:", large_gamma_mse)


# ------------------------------------------------------------
# 4. Delta plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    true_delta_of,
    label="Analytical BS Delta"
)

plt.plot(
    of_test_S,
    small_delta,
    label="Small NN Delta"
)

plt.plot(
    of_test_S,
    large_delta,
    label="Large NN Delta"
)

plt.xlabel("Stock Price S")
plt.ylabel("Delta")
plt.title("Overfitting Effect on Delta")

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 5. Gamma plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    true_gamma_of,
    label="Analytical BS Gamma"
)

plt.plot(
    of_test_S,
    small_gamma,
    label="Small NN Gamma"
)

plt.plot(
    of_test_S,
    large_gamma,
    label="Large NN Gamma"
)

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")
plt.title("Overfitting Effect on Gamma")

plt.legend()
plt.grid(True)
plt.show()

# ============================================================
# OVERFITTING MITIGATION: MORE TRAINING DATA
# Keep the large architecture unchanged
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

# ------------------------------------------------------------
# 1. More training samples
# ------------------------------------------------------------

more_training_number = 100

more_train_S = np.linspace(
    lb,
    ub,
    more_training_number
)

more_train_y_clean = bull_call_spread(
    more_train_S,
    K1,
    K2,
    r,
    T,
    sigma
)

# use the SAME noise level as before
more_noise = np.random.normal(
    0.0,
    noise_std,
    more_training_number
)

more_train_y_noisy = (
    more_train_y_clean + more_noise
)

# normalize
more_train_x_np = (
    (more_train_S - lb) / (ub - lb)
).reshape(-1, 1)

more_train_x = torch.tensor(
    more_train_x_np,
    dtype=torch.float32
)

more_train_y_tensor = torch.tensor(
    more_train_y_noisy.reshape(-1, 1),
    dtype=torch.float32
)

# ------------------------------------------------------------
# 2. SAME large architecture
# ------------------------------------------------------------

torch.manual_seed(42)
large_more_data_model = LargeOverfitNN()

# ------------------------------------------------------------
# 3. Train
# ------------------------------------------------------------

large_more_data_model = train_overfit_model(
    large_more_data_model,
    more_train_x,
    more_train_y_tensor,
    epochs=10000,
    lr=0.003
)

# ------------------------------------------------------------
# 4. Price predictions
# ------------------------------------------------------------

with torch.no_grad():

    more_train_pred = (
        large_more_data_model(more_train_x)
        .numpy()
        .flatten()
    )

    more_test_pred = (
        large_more_data_model(of_test_x)
        .numpy()
        .flatten()
    )

more_train_mse = np.mean(
    (more_train_pred - more_train_y_noisy)**2
)

more_test_mse = np.mean(
    (more_test_pred - of_test_y)**2
)

print("MORE DATA RESULTS")
print("-----------------")

print("Training samples:", more_training_number)
print("Train MSE:", more_train_mse)
print("Test MSE :", more_test_mse)

print()
print("Old sparse Large NN Test MSE:", large_test_mse)

# ------------------------------------------------------------
# 5. Greeks
# ------------------------------------------------------------

more_delta, more_gamma = model_greeks(
    large_more_data_model,
    of_test_S,
    lb,
    ub
)

more_delta_mse = np.mean(
    (more_delta - true_delta_of)**2
)

more_gamma_mse = np.mean(
    (more_gamma - true_gamma_of)**2
)

print()
print("Greek errors")

print("Delta MSE:", more_delta_mse)
print("Gamma MSE:", more_gamma_mse)

print()
print("Old Large Delta MSE:", large_delta_mse)
print("Old Large Gamma MSE:", large_gamma_mse)

# ------------------------------------------------------------
# 6. Price plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    of_test_y,
    label="Clean Black-Scholes Truth"
)

plt.plot(
    of_test_S,
    large_test_pred,
    label="Large NN - 15 Samples"
)

plt.plot(
    of_test_S,
    more_test_pred,
    label="Large NN - 100 Samples"
)

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")

plt.title("Overfitting Mitigation: Increasing Training Data")

plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------------------------
# 7. Delta comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    true_delta_of,
    label="Analytical BS Delta"
)

plt.plot(
    of_test_S,
    large_delta,
    label="Large NN - 15 Samples"
)

plt.plot(
    of_test_S,
    more_delta,
    label="Large NN - 100 Samples"
)

plt.xlabel("Stock Price S")
plt.ylabel("Delta")

plt.title("Effect of More Data on Delta")

plt.legend()
plt.grid(True)
plt.show()

# ------------------------------------------------------------
# 8. Gamma comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    true_gamma_of,
    label="Analytical BS Gamma"
)

plt.plot(
    of_test_S,
    large_gamma,
    label="Large NN - 15 Samples"
)

plt.plot(
    of_test_S,
    more_gamma,
    label="Large NN - 100 Samples"
)

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")

plt.title("Effect of More Data on Gamma")

plt.legend()
plt.grid(True)
plt.show()

"""Overfitting Mitigation Result

Increasing the number of noisy training observations from 15 to 100 reduced
the large model's price test MSE.

However, Delta and Gamma errors became substantially worse.

This shows that additional noisy observations alone are not sufficient to
control derivative instability in an overparameterized pricing model.

Reducing model complexity was more effective at stabilizing Greeks.
"""

# ============================================================
# OVERFITTING MITIGATION: L2 REGULARIZATION
# Same large model, same noisy data, same training budget
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

# ------------------------------------------------------------
# 1. Same large architecture
# ------------------------------------------------------------

regularized_large_model = LargeOverfitNN()

# ------------------------------------------------------------
# 2. Adam with L2 weight decay
# ------------------------------------------------------------

optimizer_reg = optim.Adam(
    regularized_large_model.parameters(),
    lr=0.003,
    weight_decay=0.01
)

loss_fn_reg = nn.MSELoss()

epochs_reg = 10000

for epoch in range(epochs_reg):

    pred = regularized_large_model(of_train_x)

    loss = loss_fn_reg(
        pred,
        of_train_y_tensor
    )

    optimizer_reg.zero_grad()
    loss.backward()
    optimizer_reg.step()

    if epoch % 2000 == 0:
        print(epoch, loss.item())


# ------------------------------------------------------------
# 3. Predictions
# ------------------------------------------------------------

with torch.no_grad():

    reg_train_pred = (
        regularized_large_model(of_train_x)
        .numpy()
        .flatten()
    )

    reg_test_pred = (
        regularized_large_model(of_test_x)
        .numpy()
        .flatten()
    )


# ------------------------------------------------------------
# 4. Price errors
# ------------------------------------------------------------

reg_train_mse = np.mean(
    (reg_train_pred - of_train_y_noisy)**2
)

reg_test_mse = np.mean(
    (reg_test_pred - of_test_y)**2
)


# ------------------------------------------------------------
# 5. Greeks
# ------------------------------------------------------------

reg_delta, reg_gamma = model_greeks(
    regularized_large_model,
    of_test_S,
    lb,
    ub
)

reg_delta_mse = np.mean(
    (reg_delta - true_delta_of)**2
)

reg_gamma_mse = np.mean(
    (reg_gamma - true_gamma_of)**2
)


# ------------------------------------------------------------
# 6. Summary
# ------------------------------------------------------------

print("\nREGULARIZATION RESULTS")
print("----------------------")

print("UNREGULARIZED LARGE MODEL")
print("Train MSE:", large_train_mse)
print("Test MSE :", large_test_mse)
print("Delta MSE:", large_delta_mse)
print("Gamma MSE:", large_gamma_mse)

print()

print("REGULARIZED LARGE MODEL")
print("Train MSE:", reg_train_mse)
print("Test MSE :", reg_test_mse)
print("Delta MSE:", reg_delta_mse)
print("Gamma MSE:", reg_gamma_mse)


# ------------------------------------------------------------
# 7. Price comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    of_test_y,
    label="Clean Black-Scholes Truth"
)

plt.plot(
    of_test_S,
    large_test_pred,
    label="Large NN - Unregularized"
)

plt.plot(
    of_test_S,
    reg_test_pred,
    label="Large NN - L2 Regularized"
)

plt.scatter(
    of_train_S,
    of_train_y_noisy,
    label="Noisy Training Quotes",
    s=35
)

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")
plt.title("Overfitting Mitigation with L2 Regularization")

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 8. Delta comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    true_delta_of,
    label="Analytical BS Delta"
)

plt.plot(
    of_test_S,
    large_delta,
    label="Unregularized Large NN"
)

plt.plot(
    of_test_S,
    reg_delta,
    label="L2 Regularized Large NN"
)

plt.xlabel("Stock Price S")
plt.ylabel("Delta")
plt.title("Effect of L2 Regularization on Delta")

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 9. Gamma comparison
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    of_test_S,
    true_gamma_of,
    label="Analytical BS Gamma"
)

plt.plot(
    of_test_S,
    large_gamma,
    label="Unregularized Large NN"
)

plt.plot(
    of_test_S,
    reg_gamma,
    label="L2 Regularized Large NN"
)

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")
plt.title("Effect of L2 Regularization on Gamma")

plt.legend()
plt.grid(True)
plt.show()

"""# Method A

2. Method A — Direct Constrained Spread Model

The neural network directly approximates the bull call spread price.

Financial structure:

# Hard constraints:
#   0 < V(S) < upper_bound through the sigmoid output.
#
# Soft constraint:
#   Negative Delta is penalized during training.
#
# Monotonicity is therefore encouraged rather than globally guaranteed.
"""

# ============================================================
# METHOD A
# Direct constrained bull call spread model
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

upper_bound = (K2 - K1) * np.exp(-r * T)

print("Spread upper bound:", upper_bound)


# ------------------------------------------------------------
# 1. Model
# Output sigmoid guarantees:
#
#        0 < V(S) < upper_bound
#
# ------------------------------------------------------------

class MethodA_NN(nn.Module):

    def __init__(self):
        super().__init__()

        self.hidden = nn.Sequential(
            nn.Linear(1, 50),
            nn.Softplus(),

            nn.Linear(50, 50),
            nn.Softplus()
        )

        self.output = nn.Linear(50, 1)

    def forward(self, x):

        z = self.hidden(x)
        z = self.output(z)

        # enforce price bounds
        price = upper_bound * torch.sigmoid(z)

        return price


torch.manual_seed(42)
model_A = MethodA_NN()


# ------------------------------------------------------------
# 2. Optimizer and training
# ------------------------------------------------------------

optimizer_A = optim.Adam(
    model_A.parameters(),
    lr=0.001
)

mse_loss = nn.MSELoss()

lambda_monotonicity = 1000.0

epochs_A = 15000


for epoch in range(epochs_A):

    # Need gradient with respect to input S
    x_train_A = (
        train_x.clone()
        .detach()
        .requires_grad_(True)
    )

    pred = model_A(x_train_A)

    # ordinary price fitting loss
    price_loss = mse_loss(
        pred,
        train_y_tensor
    )

    # --------------------------------------------------------
    # Delta constraint
    # --------------------------------------------------------

    dV_dx = torch.autograd.grad(
        outputs=pred,
        inputs=x_train_A,
        grad_outputs=torch.ones_like(pred),
        create_graph=True
    )[0]

    # convert normalized derivative to dV/dS
    delta_A_train = dV_dx / (ub - lb)

    # penalize ONLY negative Delta
    monotonicity_loss = torch.mean(
        torch.relu(-delta_A_train)**2
    )

    total_loss = (
        price_loss
        + lambda_monotonicity * monotonicity_loss
    )

    optimizer_A.zero_grad()
    total_loss.backward()
    optimizer_A.step()

    if epoch % 2000 == 0:

        print(
            epoch,
            "Price Loss:",
            price_loss.item(),
            "Monotonicity Loss:",
            monotonicity_loss.item()
        )


# ------------------------------------------------------------
# 3. Price prediction
# ------------------------------------------------------------

with torch.no_grad():

    pred_A = (
        model_A(test_x)
        .numpy()
        .flatten()
    )

truth_A = test_y_np.flatten()


# ------------------------------------------------------------
# 4. Price metrics
# ------------------------------------------------------------

price_mse_A = np.mean(
    (pred_A - truth_A)**2
)

negative_A = np.sum(
    pred_A < 0
)

upper_violations_A = np.sum(
    pred_A > upper_bound
)

decreasing_A = np.sum(
    np.diff(pred_A) < 0
)


print("\nMETHOD A PRICE RESULTS")
print("----------------------")

print("Price MSE:", price_mse_A)
print("Minimum Price:", pred_A.min())
print("Maximum Price:", pred_A.max())

print("Negative Price Violations:", negative_A)
print("Upper Bound Violations:", upper_violations_A)
print("Decreasing Steps:", decreasing_A)


# ------------------------------------------------------------
# 5. Greeks using autograd
# ------------------------------------------------------------

delta_A, gamma_A = model_greeks(
    model_A,
    test_S,
    lb,
    ub
)


true_delta_A = bull_call_delta(
    test_S,
    K1,
    K2,
    r,
    T,
    sigma
)

true_gamma_A = bull_call_gamma(
    test_S,
    K1,
    K2,
    r,
    T,
    sigma
)


delta_mse_A = np.mean(
    (delta_A - true_delta_A)**2
)

gamma_mse_A = np.mean(
    (gamma_A - true_gamma_A)**2
)


print("\nMETHOD A GREEK RESULTS")
print("----------------------")

print("Delta MSE:", delta_mse_A)
print("Gamma MSE:", gamma_mse_A)

print("Minimum Delta:", delta_A.min())
print("Maximum Delta:", delta_A.max())

print("Minimum Gamma:", gamma_A.min())
print("Maximum Gamma:", gamma_A.max())


# ------------------------------------------------------------
# 6. Price plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    truth_A,
    label="Black-Scholes Truth"
)

plt.plot(
    test_S,
    pred_A,
    label="Method A"
)

plt.axhline(
    upper_bound,
    linestyle="--",
    label="Theoretical Upper Bound"
)

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")

plt.title(
    "Method A: Direct Constrained Spread Pricing"
)

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 7. Delta plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    true_delta_A,
    label="Analytical BS Delta"
)

plt.plot(
    test_S,
    delta_A,
    label="Method A Delta"
)

plt.xlabel("Stock Price S")
plt.ylabel("Delta")

plt.title("Method A Delta")

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 8. Gamma plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    true_gamma_A,
    label="Analytical BS Gamma"
)

plt.plot(
    test_S,
    gamma_A,
    label="Method A Gamma"
)

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")

plt.title("Method A Gamma")

plt.legend()
plt.grid(True)
plt.show()

"""# Method B

3. Method B — Two Separately Constrained Call Models

Two neural networks independently approximate the two European call prices:

V(S) = C(S, K1) - C(S, K2)

Each call model is constrained to be:
- non-negative
- increasing in stock price
- convex in stock price

The final bull call spread is formed by subtracting the two independently
trained call models.
"""

# ============================================================
# METHOD B
# Independently constrained call models
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

# ------------------------------------------------------------
# 1. Training targets for individual calls
# ------------------------------------------------------------

call1_train_np = black_scholes_call(
    train_S, K1, r, T, sigma
).reshape(-1, 1)

call2_train_np = black_scholes_call(
    train_S, K2, r, T, sigma
).reshape(-1, 1)

call1_train_tensor = torch.tensor(
    call1_train_np,
    dtype=torch.float32
)

call2_train_tensor = torch.tensor(
    call2_train_np,
    dtype=torch.float32
)


# ------------------------------------------------------------
# 2. Constrained single-call model
# ------------------------------------------------------------

class ConstrainedCallNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(1, 50)
        self.sp1 = nn.Softplus()

        self.fc2 = nn.Linear(50, 50)
        self.sp2 = nn.Softplus()

        self.out = nn.Linear(50, 1)

    def forward(self, x):

        x = self.sp1(self.fc1(x))
        x = self.sp2(self.fc2(x))
        x = self.out(x)

        return x


# ------------------------------------------------------------
# 3. Projection onto non-negative weights
# ------------------------------------------------------------

def project_call_constraints(model):

    with torch.no_grad():

        model.fc1.weight.clamp_(min=0.0)
        model.fc2.weight.clamp_(min=0.0)
        model.out.weight.clamp_(min=0.0)

        # non-negative output bias
        model.out.bias.clamp_(min=0.0)


# ------------------------------------------------------------
# 4. Training function
# ------------------------------------------------------------

def train_constrained_call(
    model,
    x,
    y,
    epochs=15000,
    lr=0.001
):

    optimizer = optim.Adam(
        model.parameters(),
        lr=lr
    )

    loss_fn = nn.MSELoss()

    # project initial parameters
    project_call_constraints(model)

    for epoch in range(epochs):

        pred = model(x)

        loss = loss_fn(pred, y)

        optimizer.zero_grad()
        loss.backward()
        optimizer.step()

        # enforce financial structure after update
        project_call_constraints(model)

    return model


# ------------------------------------------------------------
# 5. Train the two calls independently
# ------------------------------------------------------------

torch.manual_seed(42)
call_model_K1 = ConstrainedCallNN()

torch.manual_seed(43)
call_model_K2 = ConstrainedCallNN()

call_model_K1 = train_constrained_call(
    call_model_K1,
    train_x,
    call1_train_tensor
)

call_model_K2 = train_constrained_call(
    call_model_K2,
    train_x,
    call2_train_tensor
)


# ------------------------------------------------------------
# 6. Individual call predictions
# ------------------------------------------------------------

with torch.no_grad():

    pred_call1_B = (
        call_model_K1(test_x)
        .numpy()
        .flatten()
    )

    pred_call2_B = (
        call_model_K2(test_x)
        .numpy()
        .flatten()
    )


# ------------------------------------------------------------
# 7. Construct bull call spread
# ------------------------------------------------------------

pred_B = pred_call1_B - pred_call2_B

truth_B = test_y_np.flatten()


# ------------------------------------------------------------
# 8. Price metrics
# ------------------------------------------------------------

price_mse_B = np.mean(
    (pred_B - truth_B)**2
)

negative_B = np.sum(
    pred_B < 0
)

upper_violations_B = np.sum(
    pred_B > theoretical_upper_bound
)

decreasing_B = np.sum(
    np.diff(pred_B) < 0
)


print("METHOD B PRICE RESULTS")
print("----------------------")

print("Price MSE:", price_mse_B)

print("Minimum Price:", pred_B.min())
print("Maximum Price:", pred_B.max())

print("Negative Price Violations:", negative_B)
print("Upper Bound Violations:", upper_violations_B)
print("Decreasing Steps:", decreasing_B)


# ------------------------------------------------------------
# 9. Greeks of each call
# ------------------------------------------------------------

delta_call1_B, gamma_call1_B = model_greeks(
    call_model_K1,
    test_S,
    lb,
    ub
)

delta_call2_B, gamma_call2_B = model_greeks(
    call_model_K2,
    test_S,
    lb,
    ub
)


# Spread Greeks = difference of call Greeks

delta_B = (
    delta_call1_B
    - delta_call2_B
)

gamma_B = (
    gamma_call1_B
    - gamma_call2_B
)


true_delta_B = bull_call_delta(
    test_S,
    K1,
    K2,
    r,
    T,
    sigma
)

true_gamma_B = bull_call_gamma(
    test_S,
    K1,
    K2,
    r,
    T,
    sigma
)


delta_mse_B = np.mean(
    (delta_B - true_delta_B)**2
)

gamma_mse_B = np.mean(
    (gamma_B - true_gamma_B)**2
)


print("\nMETHOD B GREEK RESULTS")
print("----------------------")

print("Delta MSE:", delta_mse_B)
print("Gamma MSE:", gamma_mse_B)

print("Minimum Delta:", delta_B.min())
print("Maximum Delta:", delta_B.max())

print("Minimum Gamma:", gamma_B.min())
print("Maximum Gamma:", gamma_B.max())


# ------------------------------------------------------------
# 10. Check ordering between calls
# Required: C(K1) >= C(K2)
# ------------------------------------------------------------

call_order_violations_B = np.sum(
    pred_call1_B < pred_call2_B
)

print(
    "\nCall ordering violations:",
    call_order_violations_B
)


# ------------------------------------------------------------
# 11. Price plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    truth_B,
    label="Black-Scholes Truth"
)

plt.plot(
    test_S,
    pred_B,
    label="Method B"
)

plt.axhline(
    theoretical_upper_bound,
    linestyle="--",
    label="Theoretical Upper Bound"
)

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")

plt.title(
    "Method B: Difference of Two Constrained Call Models"
)

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 12. Delta plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    true_delta_B,
    label="Analytical BS Delta"
)

plt.plot(
    test_S,
    delta_B,
    label="Method B Delta"
)

plt.xlabel("Stock Price S")
plt.ylabel("Delta")

plt.title("Method B Delta")

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 13. Gamma plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    true_gamma_B,
    label="Analytical BS Gamma"
)

plt.plot(
    test_S,
    gamma_B,
    label="Method B Gamma"
)

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")

plt.title("Method B Gamma")

plt.legend()
plt.grid(True)
plt.show()

"""# Method C

4. Method C — Joint Option Surface Model

A single neural network learns the call price surface:

C = C(S, K)

The strike input is reverse-normalized so that lower strikes correspond to
larger transformed inputs.

Non-negative network weights enforce:

- increasing call price with stock price
- decreasing call price with strike
- convex structure

Unlike Method B, both strikes are learned by the same model, which directly
enforces cross-strike consistency.
"""

# ============================================================
# METHOD C
# Joint constrained option surface C(S, K)
# ============================================================

np.random.seed(42)
torch.manual_seed(42)

# ------------------------------------------------------------
# 1. Surface training data
# ------------------------------------------------------------

surface_S = np.linspace(
    lb,
    ub,
    50
)

surface_K = np.linspace(
    70,
    160,
    10
)

S_grid, K_grid = np.meshgrid(
    surface_S,
    surface_K
)

S_surface = S_grid.flatten()
K_surface = K_grid.flatten()

C_surface = black_scholes_call(
    S_surface,
    K_surface,
    r,
    T,
    sigma
)

K_min = surface_K.min()
K_max = surface_K.max()


# ------------------------------------------------------------
# 2. Normalize S and reverse-normalize K
# ------------------------------------------------------------

S_norm = (
    (S_surface - lb)
    / (ub - lb)
)

# IMPORTANT:
# lower strike -> larger transformed input
K_rev_norm = (
    (K_max - K_surface)
    / (K_max - K_min)
)

surface_x_np = np.column_stack(
    [S_norm, K_rev_norm]
)

surface_y_np = C_surface.reshape(-1, 1)

surface_x = torch.tensor(
    surface_x_np,
    dtype=torch.float32
)

surface_y = torch.tensor(
    surface_y_np,
    dtype=torch.float32
)


print("Surface training samples:", len(surface_x))


# ------------------------------------------------------------
# 3. Joint constrained network
# ------------------------------------------------------------

class JointCallSurfaceNN(nn.Module):

    def __init__(self):
        super().__init__()

        self.fc1 = nn.Linear(2, 64)
        self.sp1 = nn.Softplus()

        self.fc2 = nn.Linear(64, 64)
        self.sp2 = nn.Softplus()

        self.out = nn.Linear(64, 1)

    def forward(self, x):

        x = self.sp1(
            self.fc1(x)
        )

        x = self.sp2(
            self.fc2(x)
        )

        x = self.out(x)

        return x


# ------------------------------------------------------------
# 4. Hard structural projection
# ------------------------------------------------------------

def project_surface_constraints(model):

    with torch.no_grad():

        model.fc1.weight.clamp_(min=0.0)
        model.fc2.weight.clamp_(min=0.0)
        model.out.weight.clamp_(min=0.0)

        # ensure non-negative output floor
        model.out.bias.clamp_(min=0.0)


# ------------------------------------------------------------
# 5. Train joint model
# ------------------------------------------------------------

torch.manual_seed(42)

model_C = JointCallSurfaceNN()

project_surface_constraints(
    model_C
)

optimizer_C = optim.Adam(
    model_C.parameters(),
    lr=0.001
)

loss_fn_C = nn.MSELoss()

epochs_C = 15000


for epoch in range(epochs_C):

    pred = model_C(
        surface_x
    )

    loss = loss_fn_C(
        pred,
        surface_y
    )

    optimizer_C.zero_grad()

    loss.backward()

    optimizer_C.step()

    project_surface_constraints(
        model_C
    )

    if epoch % 3000 == 0:

        print(
            epoch,
            "Surface Loss:",
            loss.item()
        )


# ------------------------------------------------------------
# 6. Helper: evaluate joint model at fixed strike
# ------------------------------------------------------------

def joint_call_prediction(
    model,
    S_values,
    K_value
):

    S_input = (
        (S_values - lb)
        / (ub - lb)
    )

    K_input = np.full_like(
        S_values,
        (K_max - K_value)
        / (K_max - K_min),
        dtype=float
    )

    x_np = np.column_stack(
        [S_input, K_input]
    )

    x = torch.tensor(
        x_np,
        dtype=torch.float32
    )

    with torch.no_grad():

        pred = (
            model(x)
            .numpy()
            .flatten()
        )

    return pred


# ------------------------------------------------------------
# 7. Predict both strikes using SAME model
# ------------------------------------------------------------

pred_call1_C = joint_call_prediction(
    model_C,
    test_S,
    K1
)

pred_call2_C = joint_call_prediction(
    model_C,
    test_S,
    K2
)

pred_C = (
    pred_call1_C
    - pred_call2_C
)

truth_C = test_y_np.flatten()


# ------------------------------------------------------------
# 8. Price metrics
# ------------------------------------------------------------

price_mse_C = np.mean(
    (pred_C - truth_C)**2
)

negative_C = np.sum(
    pred_C < 0
)

upper_violations_C = np.sum(
    pred_C > theoretical_upper_bound
)

decreasing_C = np.sum(
    np.diff(pred_C) < 0
)

ordering_C = np.sum(
    pred_call1_C < pred_call2_C
)


print("\nMETHOD C PRICE RESULTS")
print("----------------------")

print(
    "Price MSE:",
    price_mse_C
)

print(
    "Minimum Price:",
    pred_C.min()
)

print(
    "Maximum Price:",
    pred_C.max()
)

print(
    "Negative Price Violations:",
    negative_C
)

print(
    "Upper Bound Violations:",
    upper_violations_C
)

print(
    "Decreasing Steps:",
    decreasing_C
)

print(
    "Call Ordering Violations:",
    ordering_C
)


# ------------------------------------------------------------
# 9. Greeks from joint model
# ------------------------------------------------------------

def joint_call_greeks(
    model,
    S_values,
    K_value
):

    S_input = (
        (S_values - lb)
        / (ub - lb)
    )

    K_input = np.full_like(
        S_values,
        (K_max - K_value)
        / (K_max - K_min),
        dtype=float
    )

    x_np = np.column_stack(
        [S_input, K_input]
    )

    x = torch.tensor(
        x_np,
        dtype=torch.float32,
        requires_grad=True
    )

    price = model(x)

    first_grad = torch.autograd.grad(
        outputs=price,
        inputs=x,
        grad_outputs=torch.ones_like(price),
        create_graph=True
    )[0]

    dC_dxS = first_grad[:, 0:1]

    second_grad = torch.autograd.grad(
        outputs=dC_dxS,
        inputs=x,
        grad_outputs=torch.ones_like(dC_dxS),
        create_graph=False
    )[0]

    d2C_dxS2 = second_grad[:, 0:1]

    delta = (
        dC_dxS
        / (ub - lb)
    )

    gamma = (
        d2C_dxS2
        / (ub - lb)**2
    )

    return (
        delta.detach()
        .numpy()
        .flatten(),

        gamma.detach()
        .numpy()
        .flatten()
    )


delta_call1_C, gamma_call1_C = joint_call_greeks(
    model_C,
    test_S,
    K1
)

delta_call2_C, gamma_call2_C = joint_call_greeks(
    model_C,
    test_S,
    K2
)


delta_C = (
    delta_call1_C
    - delta_call2_C
)

gamma_C = (
    gamma_call1_C
    - gamma_call2_C
)


true_delta_C = bull_call_delta(
    test_S,
    K1,
    K2,
    r,
    T,
    sigma
)

true_gamma_C = bull_call_gamma(
    test_S,
    K1,
    K2,
    r,
    T,
    sigma
)


delta_mse_C = np.mean(
    (delta_C - true_delta_C)**2
)

gamma_mse_C = np.mean(
    (gamma_C - true_gamma_C)**2
)


print("\nMETHOD C GREEK RESULTS")
print("----------------------")

print(
    "Delta MSE:",
    delta_mse_C
)

print(
    "Gamma MSE:",
    gamma_mse_C
)

print(
    "Minimum Delta:",
    delta_C.min()
)

print(
    "Maximum Delta:",
    delta_C.max()
)

print(
    "Minimum Gamma:",
    gamma_C.min()
)

print(
    "Maximum Gamma:",
    gamma_C.max()
)


# ------------------------------------------------------------
# 10. Price plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    truth_C,
    label="Black-Scholes Truth"
)

plt.plot(
    test_S,
    pred_C,
    label="Method C"
)

plt.axhline(
    theoretical_upper_bound,
    linestyle="--",
    label="Theoretical Upper Bound"
)

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")

plt.title(
    "Method C: Joint Option Surface Model"
)

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 11. Delta plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    true_delta_C,
    label="Analytical BS Delta"
)

plt.plot(
    test_S,
    delta_C,
    label="Method C Delta"
)

plt.xlabel("Stock Price S")
plt.ylabel("Delta")

plt.title("Method C Delta")

plt.legend()
plt.grid(True)
plt.show()


# ------------------------------------------------------------
# 12. Gamma plot
# ------------------------------------------------------------

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    true_gamma_C,
    label="Analytical BS Gamma"
)

plt.plot(
    test_S,
    gamma_C,
    label="Method C Gamma"
)

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")

plt.title("Method C Gamma")

plt.legend()
plt.grid(True)
plt.show()

"""5. Final Comparison of Methods A, B, and C

We now compare three constrained modeling strategies for the bull call spread:

- **Method A**: directly model the spread price with structural constraints
- **Method B**: model two constrained call prices separately and subtract them
- **Method C**: learn a joint call price surface \( C(S, K) \) and derive the spread from one shared model

The goal is to compare them in terms of:

- price accuracy
- Greek accuracy
- financial consistency
- structural reliability

# Summary
"""


# final comparison table
final_summary = pd.DataFrame([
    {
        "Method": "A",
        "Idea": "Direct constrained spread pricing",
        "Price MSE": price_mse_A,
        "Delta MSE": delta_mse_A,
        "Gamma MSE": gamma_mse_A,
        "Min Price": pred_A.min(),
        "Max Price": pred_A.max(),
        "Negative Price Violations": negative_A,
        "Upper Bound Violations": upper_violations_A,
        "Decreasing Steps": decreasing_A,
        "Call Ordering Violations": np.nan
    },
    {
        "Method": "B",
        "Idea": "Difference of two constrained call models",
        "Price MSE": price_mse_B,
        "Delta MSE": delta_mse_B,
        "Gamma MSE": gamma_mse_B,
        "Min Price": pred_B.min(),
        "Max Price": pred_B.max(),
        "Negative Price Violations": negative_B,
        "Upper Bound Violations": upper_violations_B,
        "Decreasing Steps": decreasing_B,
        "Call Ordering Violations": call_order_violations_B
    },
    {
        "Method": "C",
        "Idea": "Joint constrained option surface",
        "Price MSE": price_mse_C,
        "Delta MSE": delta_mse_C,
        "Gamma MSE": gamma_mse_C,
        "Min Price": pred_C.min(),
        "Max Price": pred_C.max(),
        "Negative Price Violations": negative_C,
        "Upper Bound Violations": upper_violations_C,
        "Decreasing Steps": decreasing_C,
        "Call Ordering Violations": ordering_C
    }
])

print("FINAL COMPARISON TABLE")
print("----------------------")
print(final_summary)

final_summary


best_price_method = final_summary.loc[final_summary["Price MSE"].idxmin(), "Method"]
best_delta_method = final_summary.loc[final_summary["Delta MSE"].idxmin(), "Method"]
best_gamma_method = final_summary.loc[final_summary["Gamma MSE"].idxmin(), "Method"]

print("BEST METHOD BY METRIC")
print("---------------------")
print("Best Price MSE :", best_price_method)
print("Best Delta MSE :", best_delta_method)
print("Best Gamma MSE :", best_gamma_method)

plt.figure(figsize=(8, 5))

plt.bar(final_summary["Method"], final_summary["Price MSE"])

plt.title("Price MSE Comparison")
plt.xlabel("Method")
plt.ylabel("Price MSE")
plt.grid(True, axis="y")

plt.show()

plt.figure(figsize=(8, 5))

plt.bar(final_summary["Method"], final_summary["Gamma MSE"])

plt.title("Gamma MSE Comparison")
plt.xlabel("Method")
plt.ylabel("Gamma MSE")
plt.grid(True, axis="y")

plt.show()

plt.figure(figsize=(8, 5))

plt.bar(
    final_summary["Method"],
    final_summary["Delta MSE"]
)

plt.title("Delta MSE Comparison")
plt.xlabel("Method")
plt.ylabel("Delta MSE")
plt.grid(True, axis="y")

plt.show()

"""Final Findings

Method A — Direct Constrained Spread Model
- Achieved the lowest Price, Delta, and Gamma MSE.
- No negative-price, upper-bound, or monotonicity violations were observed.
- Directly encoding spread-level structure was the most effective approach for this specific bull call spread.

Method B — Two Independent Constrained Call Models
- Each call was modeled with individual structural constraints.
- Independent training did not preserve cross-strike consistency.
- The resulting spread exhibited negative prices, upper-bound violations, monotonicity violations, and call-ordering violations.
- This demonstrates that valid component models do not automatically produce a valid portfolio model.

Method C — Joint Option Surface Model
- A single model learned C(S, K) across multiple strikes.
- Cross-strike ordering was preserved by construction.
- No spread-level violations were observed on the evaluation grid.
- The model was more general and structurally consistent than Method B, but less accurate than Method A for this specific spread.

Overall Conclusion

Low pricing error alone is not sufficient for evaluating neural-network derivative pricing models.

Model evaluation should also include:
- financial structure,
- Delta and Gamma accuracy,
- generalization,
- and cross-instrument consistency.

For a fixed bull call spread, Method A provided the best empirical performance.
For broader multi-strike modeling, Method C provides a more extensible framework.
"""

#Final price compare

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    truth_A,
    label="Black-Scholes Truth",
    linewidth=2
)

plt.plot(
    test_S,
    pred_A,
    label="Method A"
)

plt.plot(
    test_S,
    pred_B,
    label="Method B"
)

plt.plot(
    test_S,
    pred_C,
    label="Method C"
)

plt.xlabel("Stock Price S")
plt.ylabel("Bull Call Spread Price")
plt.title("Final Price Comparison: Methods A, B, and C")

plt.legend()
plt.grid(True)
plt.savefig(
    "06_final_price_comparison.png",
    dpi=200,
    bbox_inches="tight"
)
plt.show()

# Final Gamma comparison

plt.figure(figsize=(11, 6))

plt.plot(
    test_S,
    true_gamma_A,
    label="Analytical BS Gamma",
    linewidth=2
)

plt.plot(
    test_S,
    gamma_A,
    label="Method A"
)

plt.plot(
    test_S,
    gamma_B,
    label="Method B"
)

plt.plot(
    test_S,
    gamma_C,
    label="Method C"
)

plt.xlabel("Stock Price S")
plt.ylabel("Gamma")
plt.title("Final Gamma Comparison: Methods A, B, and C")

plt.legend()
plt.grid(True)
plt.savefig(
    "07_final_gamma_comparison.png",
    dpi=200,
    bbox_inches="tight"
)
plt.show()