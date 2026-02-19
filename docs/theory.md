# Theory Notes

NeuralOpt-Alpha learns an update rule:

```
x_{t+1} = x_t - g(grad L(x_t), m_t, v_t, t; phi)
```

The meta-objective minimizes the final loss after unrolling the target optimization, encouraging generalization to flatter minima. The architecture borrows ideas from second-order methods by conditioning on second moments and layer-wise statistics, which relate to Kronecker-Factored Approximate Curvature (K-FAC) and Shampoo.

Key design ideas:

- **Coordinate-wise** processing for scalability.
- **Global context** for layer-aware updates.
- **Log-scaled features** to address gradient magnitude variance.
- **Update clipping** to stabilize meta-gradients.
