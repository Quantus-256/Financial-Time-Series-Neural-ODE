# Neural ODE Financial Time Series

## 1. Introduction
Financial data is infamous for being difficult to predict. We implement 
the Neural ODE architecture developed by Chen et al. (2018) as a way of 
measuring how intractable this task is using relatively elementary methods. 
We compare against an LSTM baseline and a naive zero-prediction baseline 
— simply predicting zero return every day. We find that neither Neural ODEs 
nor LSTMs extract meaningful predictive signal, with both models performing 
comparably to the naive baseline on held out data — a result consistent 
with the efficient market hypothesis.

## 2. Motivation
One might initially expect Neural ODEs to handle financial data well — by 
Stone-Weierstrass, smooth functions are dense in C([0,1]), suggesting that 
smooth dynamical systems can approximate arbitrary continuous paths 
arbitrarily well. However, the empirical results tell a different story.
This is better explained by the efficient market hypothesis — prices already 
incorporate all available information, making returns fundamentally 
unpredictable regardless of the model's approximation capacity. The question 
is not whether Neural ODEs can approximate the path, but whether the path 
contains learnable structure at all.

## 3. Architecture
Time Series Data → Encoder (GRU) → z(t_0) → ODE Solver → z(t_1) → Decoder → Prediction

The input financial time series (SPY daily returns) is fed into a GRU 
encoder, which compresses it into an initial hidden state z(t_0). This 
hidden state, along with a terminal time t_1 and an ansatz neural network f 
and its learned parameters θ, are fed into an ODE solver which integrates 
dz/dt = f(z, t, θ) to yield the updated hidden state z(t_1). This final 
state is passed through a linear decoder to produce the return prediction.

## 4. Results
<img width="1189" height="989" alt="image" src="https://github.com/user-attachments/assets/f0e8bc2b-4af3-4ac6-acfe-f3a3e2700e41" />


| Model | Train MAE | Val MAE |
|-------|-----------|---------|
| Naive baseline | 0.0073 | 0.0073 |
| Neural ODE | 0.0073 | 0.0084 |
| LSTM | 0.0073 | 0.0083 |

Neural ODE correlation with actual returns: -0.029 (p=0.449, not significant)

Neither model extracts meaningful predictive signal from SPY daily returns. 
The near-zero correlation and non-significant p-value confirm that predictions 
are essentially independent of actual returns, consistent with the efficient 
market hypothesis.

## 5. Limitations and Future Work
- **Stochastic dynamics** — SPY returns resemble Brownian motion, continuous 
everywhere and differentiable nowhere. This creates a fundamental tension 
with Neural ODEs which model hidden state evolution as a smooth differentiable 
dynamical system.
- **Chaotic sensitivity** — financial markets exhibit chaotic behavior with 
potentially large Lyapunov exponents. If the learned latent dynamics inherit 
this chaos, the adjoint method's backward trajectory reconstruction could 
accumulate exponential numerical error — a limitation Chen et al. acknowledge 
but dismiss for smoother domains like image generation.
- **Efficient market hypothesis** — the failure is informational, not 
architectural. Returns may be fundamentally unpredictable regardless of model 
complexity.
- **Simplified architecture** — the current implementation is a deterministic 
version of the full Latent ODE proposed by Chen et al., which uses a 
variational encoder inferring a distribution over z(t_0) trained with an ELBO 
objective. This is left for v2.
- **Single feature** — only SPY returns used. Future work could incorporate 
volume, VIX, sector returns, and macroeconomic indicators.
- **Neural SDEs** — adding a diffusion term dz = f(z,t)dt + g(z,t)dW is 
mathematically more appropriate for stochastic financial data.
- **Volatility prediction** — predicting next day volatility rather than 
returns may be more tractable, as volatility is more persistent than returns.

## 6. How to Run
pip install torch torchdiffeq yfinance numpy matplotlib scipy jupyter

Open and run neural_ode_finance.ipynb in Jupyter or Google Colab.
