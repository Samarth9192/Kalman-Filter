import numpy as np
import matplotlib.pyplot as plt
dt = 1.0  # time step
A = np.array([[1, 0, dt, 0],   # State transition matrix
              [0, 1, 0, dt],
              [0, 0, 1,  0],
              [0, 0, 0,  1]])
# Measurement matrix
H = np.array([[1, 0, 0, 0], 
              [0, 1, 0, 0]])
Q = 0.01 * np.eye(4)   # process noise
R = 10.0 * np.eye(2)   # measurement noise

x = np.array([0, 0, 1, 1])   # initial state
P = 100 * np.eye(4)          # initial covariance
n_steps = 50
true_states = []
measurements = []

for _ in range(n_steps):
    x = A @ x
    true_states.append(x.copy())
    
    noise = np.random.multivariate_normal([0, 0], R)
    z = H @ x + noise
    measurements.append(z)
x_est = np.array([0, 0, 1, 1])
P_est = 100 * np.eye(4)
estimates = []

for z in measurements:
    # Predict
    x_pred = A @ x_est
    P_pred = A @ P_est @ A.T + Q

    # Update
    K = P_pred @ H.T @ np.linalg.inv(H @ P_pred @ H.T + R)
    x_est = x_pred + K @ (z - H @ x_pred)
    P_est = (np.eye(4) - K @ H) @ P_pred

    estimates.append(x_est.copy())

true_states = np.array(true_states)
measurements = np.array(measurements)
estimates = np.array(estimates)

plt.figure(figsize=(10, 6))
plt.plot(true_states[:,0], true_states[:,1], 
         'g-', linewidth=2, label='True Path')
plt.scatter(measurements[:,0], measurements[:,1], 
            c='red', s=20, alpha=0.5, label='Noisy Measurements')
plt.plot(estimates[:,0], estimates[:,1], 
         'b--', linewidth=2, label='Kalman Estimate')
plt.xlabel('X Position')
plt.ylabel('Y Position')
plt.title('UAV Tracking — True vs Noisy vs Kalman Estimate')
plt.legend()
plt.grid(True)
plt.show()

errors = np.linalg.norm(true_states[:,:2] - estimates[:,:2], axis=1)

plt.figure(figsize=(10, 4))
plt.plot(errors, 'b-', linewidth=2)
plt.xlabel('Time Step')
plt.ylabel('Position Error')
plt.title('Kalman Filter Estimation Error Over Time')
plt.grid(True)
plt.show()