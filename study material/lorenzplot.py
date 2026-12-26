import numpy as np
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
# defining lorenz parameters
sigma=10
rho=28
beta=8/3
#defining lorenz equations
def lorenz(t,state):
    x,y,z=state
    dx=sigma*(y-x)
    dy=x*(rho-z)-y
    dz=x*y-beta*z
    
    return[dx,dy,dz]
#intial conditions
initial_state=[0,1,1.05]
t=np.linspace(0,50,10000)
solution=solve_ivp(
    lorenz,
    [0,50],
    initial_state,
    t_eval=t
)
x=solution.y[0]
y=solution.y[1]
z=solution.y[2]

fig=plt.figure(figsize=(10,7))
ax=fig.add_subplot(111,projection='3d')
ax.plot(x,y,z,linewidth=0.5)
ax.set_xlabel("X axis")
ax.set_ylabel("Y axis")
ax.set_zlabel("Z axis")

plt.show()
