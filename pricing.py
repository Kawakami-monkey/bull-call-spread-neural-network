"""
Black-Scholes pricing functions and analytical Greeks
used as benchmarks throughout the project.
"""

import numpy as np
from scipy.stats import norm


def black_scholes_call(S, K, r, T, sigma):
    """Return the Black-Scholes price of a European call option."""
    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    d2 = d1 - sigma * np.sqrt(T)

    return (
        S * norm.cdf(d1)
        - K * np.exp(-r * T) * norm.cdf(d2)
    )


def bull_call_spread(S, K1, K2, r, T, sigma):
    """Return the Black-Scholes value of a bull call spread."""
    if K1 >= K2:
        raise ValueError(
            "Bull call spread requires K1 < K2."
        )

    call_low_strike = black_scholes_call(
        S, K1, r, T, sigma
    )

    call_high_strike = black_scholes_call(
        S, K2, r, T, sigma
    )

    return call_low_strike - call_high_strike


def black_scholes_delta(S, K, r, T, sigma):
    """Return the Black-Scholes Delta of a European call."""
    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    return norm.cdf(d1)


def black_scholes_gamma(S, K, r, T, sigma):
    """Return the Black-Scholes Gamma of a European call."""
    d1 = (
        np.log(S / K)
        + (r + 0.5 * sigma**2) * T
    ) / (sigma * np.sqrt(T))

    return (
        norm.pdf(d1)
        / (S * sigma * np.sqrt(T))
    )


def bull_call_delta(S, K1, K2, r, T, sigma):
    """Return the Delta of a bull call spread."""
    return (
        black_scholes_delta(S, K1, r, T, sigma)
        - black_scholes_delta(S, K2, r, T, sigma)
    )


def bull_call_gamma(S, K1, K2, r, T, sigma):
    """Return the Gamma of a bull call spread."""
    return (
        black_scholes_gamma(S, K1, r, T, sigma)
        - black_scholes_gamma(S, K2, r, T, sigma)
    )