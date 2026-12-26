
import numpy as np
import matplotlib.pyplot as plt

# 1. Generate a pure sine wave
t = np.linspace(0, 20 * np.pi, 1000)
signal = np.sin(t)

# 2. Calculate pairwise distances
distance_matrix = np.abs(
    signal[:, None] - signal[None, :]
)

# 3. Set recurrence threshold
epsilon = 0.1

# 4. Generate recurrence matrix
recurrence_matrix = (
    distance_matrix <= epsilon
).astype(int)

# 5. Plot signal and recurrence plot
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# Original sine wave
ax[0].plot(t, signal)
ax[0].set_title("Pure Sine Wave")
ax[0].set_xlabel("Time")
ax[0].set_ylabel("Amplitude")
ax[0].grid()

# Recurrence plot
ax[1].imshow(
    recurrence_matrix,
    cmap="binary",
    origin="lower",
    aspect="equal"
)

ax[1].set_title("Periodic Recurrence Plot")
ax[1].set_xlabel("Time Index")
ax[1].set_ylabel("Time Index")

plt.tight_layout()
plt.show()
