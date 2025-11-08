import numpy as np
from scipy.integrate import solve_ivp
import matplotlib.pyplot as plt
import math
# --- CONSTANTS ---
G = 9.81  # Acceleration due to gravity (m/s^2)


def projectile_drag_ode(t, Y, m, b):
    """
    Defines the derivatives for projectile motion with linear air drag.
    Y = [x, vx, y, vy]
    """

    x, vx, y, vy = Y

    # 1. Velocities (First derivatives are the current velocities)
    dxdt = vx
    dydt = vy

    # 2. Accelerations (Second derivatives, based on Forces/Mass)

    # ax = - (b/m) * vx  (Only drag in x-direction)
    ax = (-b) * math.sqrt(vx**2 + vy**2)*vx

    # ay = -G - (b/m) * vy (Gravity and drag in y-direction)
    ay = - G - (b) * math.sqrt(vx**2 + vy**2)*vy

    return [dxdt, ax, dydt, ay]


def simulate(angles):
    m_val = 1.0     # Mass (kg)
    b_val = 0.1     # Drag coefficient (kg/s)
    v0 = 30.0       # Initial speed (m/s)
    # --- PLOTTING ---
    plt.figure(figsize=(10, 6))
    for angle in angles:
        # --- SIMULATION SETUP ---
        theta = np.deg2rad(angle) # Launch angle (45 degrees)

        # Initial State Vector: Y0 = [x(0), vx(0), y(0), vy(0)]
        Y0 = [0.0, v0 * np.cos(theta), 0.0, v0 * np.sin(theta)]

        # Time span (integrate until t=6 seconds)
        t_span = (0, 6)
        t_eval = np.linspace(t_span[0], t_span[1], 300)

        # --- SOLVE ---
        sol = solve_ivp(
            fun=projectile_drag_ode,
            t_span=t_span,
            y0=Y0,
            t_eval=t_eval,
            args=(m_val, b_val) # Pass m and b to the ODE function
        )


        # sol.y[0] is x(t), sol.y[2] is y(t)
        plt.plot(sol.y[0], sol.y[2], label='theta = {} degrees'.format(angle))



    plt.title('dans projectile ($x, y$) with Linear Air Drag')
    plt.xlabel('Horizontal Position x (m)')
    plt.ylabel('Vertical Position y (m)')
    plt.legend()
    plt.grid(True)
    plt.ylim(bottom=0)
    plt.show()

if __name__ == '__main__':
    angles = np.arange(10, 80, 10)
    simulate(angles)
