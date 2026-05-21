import numpy as np
import matplotlib.pyplot as plt

# Reactor parameters
Ca0 = 1.0       # feed concentration mol/L
T0 = 350.0      # feed temperature K
tau = 5.0       # residence time min
k0 = 7.2e10     # pre-exponential factor
EaR = 8750.0    # Ea/R in K
dH = -5e4       # heat of reaction J/mol
rhocp = 500.0   # heat capacity J/L.K
UAcp = 150.0    # heat transfer min-1
Tj = 300.0      # jacket temperature K

dt = 0.01       # time step in minutes
t_end = 5.0     # total simulation time
steps = int(t_end / dt)

def cstr_model(x):
    Ca, T = x
    k = k0 * np.exp(-EaR / T)
    dCa = (Ca0 - Ca) / tau - k * Ca
    dT = (T0 - T) / tau + (-dH / rhocp) * k * Ca - UAcp * (T - Tj)
    return np.array([dCa, dT])

def jacobian(x):
    Ca, T = x
    k = k0 * np.exp(-EaR / T)
    dkdT = k * EaR / T**2

    # df1/dCa, df1/dT
    df1_dCa = -1/tau - k
    df1_dT = -dkdT * Ca

    # df2/dCa, df2/dT
    df2_dCa = (-dH / rhocp) * k
    df2_dT = -1/tau + (-dH / rhocp) * dkdT * Ca - UAcp

    return np.array([[df1_dCa, df1_dT],
                     [df2_dCa, df2_dT]])

Q = np.diag([0.001, 0.1])    # process noise
R = np.array([[4.0]])         # measurement noise
H = np.array([[0, 1]])        # we only measure temperature

x_true = np.array([0.5, 350.0])    # true initial state
x_est = np.array([0.6, 360.0])     # filter initial guess
P = np.diag([0.1, 100.0])          # initial covariance

true_states = []
estimates = []
measurements = []

for _ in range(steps):
    # Simulate true system
    x_true = x_true + dt * cstr_model(x_true)
    true_states.append(x_true.copy())

    # Noisy temperature measurement
    z = H @ x_true + np.random.normal(0, 2.0)
    measurements.append(z)

    # EKF Predict
    F = np.eye(2) + dt * jacobian(x_est)
    x_pred = x_est + dt * cstr_model(x_est)
    P_pred = F @ P @ F.T + Q

    # EKF Update
    S = H @ P_pred @ H.T + R
    K = P_pred @ H.T @ np.linalg.inv(S)
    x_est = x_pred + K @ (z - H @ x_pred)
    P = (np.eye(2) - K @ H) @ P_pred

    estimates.append(x_est.copy())

true_states = np.array(true_states)
estimates = np.array(estimates)
measurements = np.array(measurements)
time = np.linspace(0, t_end, steps)

# Plot 1 - Temperature
plt.figure(figsize=(10, 5))
plt.plot(time, true_states[:, 1], 'g-', linewidth=2, label='True Temperature')
plt.plot(time, measurements, 'r.', markersize=3, alpha=0.4, label='Noisy Measurements')
plt.plot(time, estimates[:, 1], 'b--', linewidth=2, label='EKF Estimate')
plt.xlabel('Time (min)')
plt.ylabel('Temperature (K)')
plt.title('CSTR Temperature — True vs Noisy vs EKF Estimate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot 2 - Concentration
plt.figure(figsize=(10, 5))
plt.plot(time, true_states[:, 0], 'g-', linewidth=2, label='True Concentration')
plt.plot(time, estimates[:, 0], 'b--', linewidth=2, label='EKF Estimate')
plt.xlabel('Time (min)')
plt.ylabel('Concentration Ca (mol/L)')
plt.title('CSTR Concentration — True vs EKF Estimate')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# Plot 3 - Estimation Error
Ca_error = np.abs(true_states[:, 0] - estimates[:, 0])
T_error = np.abs(true_states[:, 1] - estimates[:, 1])

plt.figure(figsize=(10, 5))
plt.plot(time, Ca_error, 'r-', linewidth=2, label='Concentration Error')
plt.plot(time, T_error, 'b-', linewidth=2, label='Temperature Error')
plt.xlabel('Time (min)')
plt.ylabel('Absolute Error')
plt.title('EKF Estimation Error Over Time')
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()