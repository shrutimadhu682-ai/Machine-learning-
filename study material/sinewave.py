
import numpy as np
import matplotlib.pyplot as plt
from pyts.image import RecurrencePlot

# Step 1: Generation of pure sine wave
t = np.linspace(0, 10, 500)
signal = np.sin(2 * np.pi * 1 * t)

# Step 2: Reshape signal for recurrence plot
X = signal.reshape(1, -1)

# Step 3: Generating recurrence plot
rp = RecurrencePlot(threshold='point', percentage=20)
X_rp = rp.fit_transform(X)

# Step 4: Plot original sine wave and recurrence plot
plt.figure(figsize=(12, 5))

plt.subplot(1, 2, 1)
plt.plot(t, signal)
plt.title("Pure Sine Wave")
plt.xlabel("Time")
plt.ylabel("Amplitude")
plt.grid()

plt.subplot(1, 2, 2)
plt.imshow(X_rp[0], cmap='binary', origin='lower')
plt.title("Recurrence Plot")
plt.xlabel("Time")
plt.ylabel("Time")

plt.tight_layout()
plt.show()
