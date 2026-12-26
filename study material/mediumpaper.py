import numpy as np
import matplotlib.pyplot as plt
from pyts.image import RecurrencePlot
from scipy.integrate import solve_ivp

# Set a seed for reproducibility
np.random.seed(42)

# Length of each time series
n = 200
t = np.linspace(0, 4 * np.pi, n)

# --------------------------------------------
# 1. Periodic signal: Sine wave
# --------------------------------------------
signal1 = np.sin(t)

# --------------------------------------------
# 2. Chaotic signal: Lorenz attractor (x-dim)
# --------------------------------------------
def lorenz(t, xyz, sigma=10., rho=28., beta=8./3.):
    x, y, z = xyz
    return [sigma * (y - x), x * (rho - z) - y, x * y - beta * z]

sol = solve_ivp(lorenz, [0, 25], [1, 1, 1], t_eval=np.linspace(0, 25, n))
signal2 = sol.y[0]  # x-dimension of Lorenz attractor

# --------------------------------------------
# 3. Random noise
# --------------------------------------------
signal3 = np.random.normal(0, 1, n)

# --------------------------------------------
# Combine all signals
# --------------------------------------------
signals = [signal1, signal2, signal3]
titles = ['1. Periodic (Sine Wave)', '2. Chaotic (Lorenz x)', '3. Random (Noise)']

# --------------------------------------------
# Plot signals
# --------------------------------------------
fig, axs = plt.subplots(3, 2, figsize=(12, 10))

# Recurrence plot transformer
rp = RecurrencePlot(threshold='point', percentage=10)

for i, (signal, title) in enumerate(zip(signals, titles)):
    # Plot signal
    axs[i, 0].plot(signal, color='red')
    axs[i, 0].set_title(f'{title} - Time Series')
    axs[i, 0].set_xlabel('Time')
    axs[i, 0].set_ylabel('Value')

    # Compute and plot recurrence plot
    rp_image = rp.fit_transform(signal.reshape(1, -1))[0]
    axs[i, 1].imshow(rp_image, cmap='binary', origin='lower')
    axs[i, 1].set_title(f'{title} - Recurrence Plot')
    axs[i, 1].set_xlabel('Time')
    axs[i, 1].set_ylabel('Time')

plt.tight_layout()
plt.show()