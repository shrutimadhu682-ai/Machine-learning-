
import numpy as np
import matplotlib.pyplot as plt

# 1. Generate a sample ECG-like signal
t = np.linspace(0, 10, 200)
signal = np.sin(2 * np.pi * t) + 0.2 * np.sin(6 * np.pi * t)

# 2. Create phase-space coordinates (2D)
tau = 5
X1 = signal[:-tau]
X2 = signal[tau:]

phase_space = np.column_stack((X1, X2))

# 3. Calculate the R-matrix (Euclidean distances)
R = np.linalg.norm(
    phase_space[:, None, :] - phase_space[None, :, :],
    axis=2
)

# 4. Apply threshold to create binary recurrence matrix
epsilon = 0.5
R_binary = (R <= epsilon).astype(int)

# 5. Visualize results
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

axes[0].plot(t, signal)
axes[0].set_title("Original Signal")
axes[0].set_xlabel("Time")
axes[0].set_ylabel("Amplitude")

axes[1].imshow(R, cmap="viridis", origin="lower")
axes[1].set_title("Unthresholded R-Matrix")
axes[1].set_xlabel("Time Index")
axes[1].set_ylabel("Time Index")

axes[2].imshow(R_binary, cmap="binary", origin="lower")
axes[2].set_title("Thresholded R-Matrix")
axes[2].set_xlabel("Time Index")
axes[2].set_ylabel("Time Index")

plt.tight_layout()
plt.show()
