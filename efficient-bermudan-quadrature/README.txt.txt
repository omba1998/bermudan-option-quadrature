# bermudan-option-quadrature

This project studies and implements numerical methods for pricing
Bermudan put options using a simplified quadrature approach.

The methodology is based on the Simpson quadrature scheme applied on a
fixed log-price grid, combined with the Penultimate Time-Step
Black–Scholes (PTBS) smoothing technique to ensure numerical stability
and fast convergence.

Several implementations are provided and compared:
- A naïve quadrature approach without smoothing,
- A PTBS-enhanced quadrature method,
- An optimized dense-matrix formulation,
- A sparse (CSR) matrix implementation,
- A memory-efficient approach based on Appendix A, storing only the
  active transition bands.

The project reproduces key numerical results and figures from the
literature, evaluates convergence and performance, and compares accuracy
and computational efficiency across methods.
