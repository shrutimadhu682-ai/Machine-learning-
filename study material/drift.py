
import numpy as np
import matplotlib.pyplot as plt

# Step 1: Generate a time axis
t = np.linspace(0, 20 * np.pi, 1000)

# Step 2: Create a sine wave with gradually increasing amplitude
amplitude = 1 + 0.05 * t
signal = amplitude * np.sin(t)

# Step 3: Calculate pairwise distances
distance_matrix = np.abs(
    signal[:, None] - signal[None, :]
)

# Step 4: Set recurrence threshold
epsilon = 0.5

# Step 5: Generate recurrence matrix
recurrence_matrix = (
    distance_matrix <= epsilon
).astype(int)

# Step 6: Plot signal and recurrence plot
fig, ax = plt.subplots(1, 2, figsize=(13, 5))

# Original signal
ax[0].plot(t, signal)
ax[0].set_title("ECG-like Signal with Amplitude Drift")
ax[0].set_xlabel("Time")
ax[0].set_ylabel("Amplitude")

# Recurrence Plot
ax[1].imshow(
    recurrence_matrix,
    cmap="binary",
    origin="upper",
    aspect="auto"
)

ax[1].set_title("Drift Recurrence Plot")
ax[1].set_xlabel("Time Index")
ax[1].set_ylabel("Time Index")

plt.tight_layout()
plt.show()
