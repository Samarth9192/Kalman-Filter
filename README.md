# Kalman Filter Examples

This project contains two small Python simulations that demonstrate Kalman filtering for state estimation:

- `Case-1.py`: a standard Kalman Filter for 2D UAV position tracking.
- `case-2.py`: an Extended Kalman Filter (EKF) for a nonlinear continuous stirred-tank reactor (CSTR) model.

Both examples simulate a true system, generate noisy measurements, estimate hidden states with a filter, and plot the results.

## Project Structure

```text
.
├── Case-1.py
├── case-2.py
└── README.md
```

## Requirements

The scripts use:

- Python 3
- NumPy
- Matplotlib

Install the dependencies with:

```bash
pip install numpy matplotlib
```

If you are using the included virtual environment, activate it first:

```bash
source .venv/bin/activate
```

## Case 1: UAV Tracking With a Kalman Filter

`Case-1.py` models a UAV moving in 2D with a constant velocity model. The state vector is:

```text
[x_position, y_position, x_velocity, y_velocity]
```

The script:

1. Simulates the UAV's true path.
2. Adds noisy position measurements.
3. Uses a linear Kalman Filter to estimate the position and velocity.
4. Plots the true path, noisy measurements, estimated path, and position error.

Run it with:

```bash
python Case-1.py
```

## Case 2: CSTR State Estimation With an Extended Kalman Filter

`case-2.py` models a nonlinear continuous stirred-tank reactor. The state vector is:

```text
[concentration, temperature]
```

Only temperature is measured directly. The EKF estimates both temperature and concentration using the nonlinear reactor model and its Jacobian.

The script:

1. Simulates the true nonlinear CSTR dynamics.
2. Generates noisy temperature measurements.
3. Uses an Extended Kalman Filter to estimate reactor states.
4. Plots temperature estimation, concentration estimation, and absolute estimation error.

Run it with:

```bash
python case-2.py
```

## Output

Each script opens Matplotlib figures showing:

- The true system behavior.
- Noisy measurements.
- Filter estimates.
- Estimation error over time.

Because the measurements include random noise, the exact plots may change slightly each time the scripts are run.

## Notes

- `Case-1.py` uses a linear state-space model, so a standard Kalman Filter is sufficient.
- `case-2.py` uses nonlinear reactor dynamics, so it uses an Extended Kalman Filter with a Jacobian matrix.
- The examples are intended for learning and visualization rather than production control or estimation systems.
