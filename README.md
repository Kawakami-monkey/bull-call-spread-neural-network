# Financially Constrained Neural Networks for Bull Call Spread Pricing

## Overview

This project investigates neural-network approaches to pricing a European bull call spread while preserving important financial structure.

A neural network can achieve a low pricing error while still producing financially inconsistent predictions or unreliable Greeks. For derivative-pricing applications, price MSE alone is therefore not sufficient.

This project evaluates neural-network pricing models using:

- Pricing accuracy
- Financial bounds
- Monotonicity
- Delta accuracy
- Gamma accuracy
- Cross-strike consistency
- Generalization under overfitting

Black-Scholes prices and analytical Greeks are used as benchmarks throughout the project.

---

## Bull Call Spread

A European bull call spread consists of:

- A long European call with strike \(K_1\)
- A short European call with strike \(K_2\)
- \(K_1 < K_2\)

Its value is

\[
V(S) = C(S,K_1) - C(S,K_2).
\]

Under the Black-Scholes model, the spread has important structural properties:

- Non-negative price
- A theoretical upper price bound
- Non-negative Delta
- Gamma that may change sign

The discounted upper bound is

\[
V(S) \leq (K_2-K_1)e^{-rT}.
\]

An important consequence is that a bull call spread is **not globally convex** in the stock price. Therefore, simply imposing a positive-Gamma or global-convexity constraint on the portfolio would be incorrect.

---

## Black-Scholes Benchmark

The project implements Black-Scholes pricing and analytical Greeks in `pricing.py`.

The module provides:

```python
black_scholes_call()
bull_call_spread()

black_scholes_delta()
black_scholes_gamma()

bull_call_delta()
bull_call_gamma()
```

These functions provide the analytical benchmark used to evaluate all neural-network models.

---

## 1. Unconstrained Neural Networks

The first experiment studies standard neural-network approximations without financial constraints.

Two activation choices are considered:

- ReLU
- Softplus

### ReLU Baseline

The ReLU network produces a visually reasonable approximation of the bull call spread price.

![Baseline ReLU Price](results/01_baseline_relu_price.png)

However, the corresponding Gamma is highly unstable.

![Baseline ReLU Gamma](results/02_baseline_relu_gamma.png)

Because a ReLU network represents the price function as a piecewise-linear function, its first derivative is piecewise constant and its second derivative becomes unreliable around the network's breakpoints.

This demonstrates an important point:

> A visually accurate price fit does not imply reliable Greeks.

### Softplus Baseline

Replacing ReLU with Softplus removes the sharp activation kinks and produces a smoother approximation.

However, smoothness alone does not guarantee:

- Correct price bounds
- Positive Delta
- Accurate Greeks
- Financial consistency

This motivates the introduction of explicit financial structure.

---

## 2. Controlled Overfitting Experiment

A controlled experiment compares a small neural network with a highly overparameterized network.

Both models use the same Tanh activation function, while model capacity is changed substantially.

The experiment uses only 15 noisy training observations.

- Small model: 321 trainable parameters
- Large model: 33,409 trainable parameters

The large model nearly interpolates the noisy training observations, while its out-of-sample error is worse than that of the smaller model.

![Controlled Overfitting Stress Test](results/03_overfitting_small_vs_large.png)

The problem becomes even more apparent when examining Gamma.

![Overfitting Effect on Gamma](results/04_overfitting_gamma.png)

The overparameterized model generates large oscillations in its derivative estimates even though its training error is extremely small.

This illustrates why overfitting is especially dangerous in derivative pricing: small distortions in the learned price function can become much larger when differentiated.

---

## 3. Overfitting Mitigation

Two approaches are investigated:

### Increasing Training Data

The number of noisy observations is increased from 15 to 100 while keeping the large neural-network architecture unchanged.

The additional observations improve price test MSE.

However, Delta and Gamma errors become substantially worse.

This negative result is important:

> More noisy data alone does not necessarily stabilize derivative estimates in an overparameterized model.

The result suggests that model capacity and regularization matter independently of sample size.

### L2 Regularization

The same large model is then trained using L2 weight regularization.

The regularized model produces substantially smoother Gamma estimates.

![L2 Regularization Gamma](results/05_l2_regularization_gamma.png)

This experiment shows that controlling model complexity can significantly improve Greek stability even when pricing data are noisy.

---

# Constrained Pricing Methods

Three financially motivated modeling approaches are then compared.

---

## Method A — Direct Constrained Spread Model

Method A directly learns the bull call spread price.

The model uses a bounded sigmoid output:

\[
V(S)
=
(K_2-K_1)e^{-rT}
\cdot
\sigma(f_\theta(S)).
\]

This produces the hard price constraint

\[
0 < V(S) < (K_2-K_1)e^{-rT}.
\]

Negative Delta is discouraged using a derivative penalty during training.

The total loss has the form

\[
L
=
L_{\text{price}}
+
\lambda
L_{\text{monotonicity}},
\]

where

\[
L_{\text{monotonicity}}
=
\mathbb{E}
\left[
\max(-\Delta,0)^2
\right].
\]

Therefore:

- The price bounds are enforced by construction.
- Negative Delta is penalized.
- Global convexity is not imposed because the spread Gamma is allowed to change sign.

The Delta condition is a **soft constraint**, so monotonicity is evaluated numerically on the test grid rather than assumed to be globally guaranteed.

---

## Method B — Two Independently Constrained Call Models

Method B separately models the two European call options:

\[
C(S,K_1)
\]

and

\[
C(S,K_2).
\]

Each call network uses Softplus activations and non-negative projected weights to encourage the appropriate single-call structure.

The bull call spread is then constructed as

\[
V(S)
=
\hat C(S,K_1)
-
\hat C(S,K_2).
\]

This approach reveals an important weakness.

Even when each component model is individually constrained, independently trained models do not automatically preserve relationships across strikes.

Possible portfolio-level problems include:

- Negative spread prices
- Incorrect ordering between call prices
- Monotonicity violations
- Unstable portfolio Greeks

The experiment therefore demonstrates that:

> Individually valid component models do not automatically produce a financially consistent portfolio.

---

## Method C — Joint Option Surface Model

Method C replaces the two independent models with a single neural network that learns the call-price surface

\[
C = C(S,K).
\]

Both stock price and strike are model inputs.

The strike input is reverse-normalized so that lower strikes correspond to larger transformed inputs.

Combined with non-negative network weights, this allows the model to preserve important directional relationships:

\[
\frac{\partial C}{\partial S} \geq 0
\]

and

\[
\frac{\partial C}{\partial K} \leq 0.
\]

Both calls in the spread are generated by the same learned surface:

\[
V(S)
=
\hat C(S,K_1)
-
\hat C(S,K_2).
\]

Unlike Method B, Method C directly introduces shared cross-strike structure.

This makes the model more extensible for multi-strike option-pricing applications.

---

# Final Comparison

The three constrained approaches are evaluated using:

- Price MSE
- Delta MSE
- Gamma MSE
- Negative-price violations
- Upper-bound violations
- Monotonicity violations
- Cross-strike ordering violations

## Price Comparison

![Final Price Comparison](results/06_final_price_comparison.png)

For this fixed bull call spread, Method A provides the strongest empirical pricing accuracy.

Method C is somewhat less accurate for this particular portfolio but provides a more general framework for learning prices across multiple strikes.

## Gamma Comparison

![Final Gamma Comparison](results/07_final_gamma_comparison.png)

The Gamma comparison highlights differences that are much less obvious from price curves alone.

This reinforces the central conclusion of the project:

> Derivative-pricing models should be evaluated on both price accuracy and derivative quality.

---

# Main Findings

The experiments lead to several conclusions.

**1. Low price error is not enough.**

A neural network can closely approximate an option price while producing unreliable Delta and Gamma estimates.

**2. Smooth activation functions help but do not impose financial structure.**

Softplus improves differentiability compared with ReLU, but does not guarantee financially valid predictions.

**3. Overparameterization can severely damage Greeks.**

The large network almost perfectly fits noisy observations but produces significantly worse derivative estimates.

**4. More noisy data is not automatically a solution.**

Increasing the sample size improves price MSE in the experiment while making Delta and Gamma substantially worse.

**5. Regularization can improve derivative stability.**

L2 regularization significantly reduces the oscillatory behavior of the overparameterized model.

**6. Portfolio-level constraints matter.**

Method B shows that individually constrained securities do not necessarily create a constrained portfolio when trained independently.

**7. Shared structural models improve consistency.**

Method C preserves cross-strike relationships by learning the entire option surface with one model.

**8. The appropriate model depends on the objective.**

For the fixed bull call spread studied here, Method A provides the strongest empirical performance.

For broader multi-strike applications, Method C provides a more extensible modeling framework.

---

# Project Structure

```text
neural-network-option-pricing/
│
├── bull_call_spread.py
├── pricing.py
├── README.md
├── requirements.txt
├── .gitignore
│
├── results/
│   ├── 01_baseline_relu_price.png
│   ├── 02_baseline_relu_gamma.png
│   ├── 03_overfitting_small_vs_large.png
│   ├── 04_overfitting_gamma.png
│   ├── 05_l2_regularization_gamma.png
│   ├── 06_final_price_comparison.png
│   └── 07_final_gamma_comparison.png
│
└── tests/
    └── test_pricing.py
```

---

# Testing

The analytical pricing module is tested independently from the neural-network training script.

The test suite verifies:

- A known Black-Scholes call value
- Bull call spread construction
- Invalid strike ordering
- Bull call spread price bounds
- Analytical Delta
- Analytical Gamma
- Portfolio Greeks as differences of component Greeks

Run the tests with:

```bash
python3 -m pytest -q
```

Current test suite:

```text
7 passed
```

---

# Installation

Clone the repository and install the required dependencies:

```bash
python3 -m pip install -r requirements.txt
```

Main dependencies include:

```text
numpy
scipy
pandas
matplotlib
torch
pytest
```

---

# Running the Project

Run the complete neural-network experiment with:

```bash
python3 bull_call_spread.py
```

The script trains the baseline and constrained neural networks, evaluates price and Greek errors, and generates the comparison figures used in this repository.

---

# Technologies

Python  
NumPy  
SciPy  
Pandas  
Matplotlib  
PyTorch  
pytest

---

# Overall Conclusion

Neural-network derivative pricing should not be treated as a standard regression problem.

A model with excellent price MSE can still violate financial structure, overfit noisy observations, or produce unstable Greeks.

For derivative-pricing applications, model evaluation should therefore consider:

\[
\boxed{
\text{Pricing Accuracy}
+
\text{Financial Structure}
+
\text{Greek Stability}
+
\text{Generalization}
}
\]

rather than price error alone.

For the specific bull call spread studied in this project, the direct constrained model provides the best empirical performance.

For more general multi-strike modeling, the joint option-surface approach provides a more scalable framework.