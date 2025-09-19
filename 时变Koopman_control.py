import logging
import numpy as np
import matplotlib.pyplot as plt

logger = logging.getLogger(__name__)

# -------------------- OnlineModel Class -------------------- #

class OnlineModel:
    def __init__(self, n: int, m: int, alpha: float = 0.9):
        assert isinstance(n, int) and n >= 1
        assert isinstance(m, int) and m >= 1
        assert 0 < alpha <= 1
        self._n = n
        self._m = m
        self._alpha = alpha
        self._t = 0
        self._A = np.zeros([m, n])
        self._P = np.zeros([n, n])
        self._initialize()
        self._ready = False

    def _initialize(self):
        epsilon = 1e-15
        self._A = np.random.randn(self._m, self._n) * 1e-6
        self._P = np.identity(self._n) / epsilon

    def initialize(self, X: np.ndarray, Y: np.ndarray):
        X, Y = np.array(X).reshape(self._n, -1), np.array(Y).reshape(self._m, -1)
        assert X.shape[1] == Y.shape[1]
        p = X.shape[1]
        assert p >= max(self._n, self._m)
        assert np.linalg.matrix_rank(X) >= min(self._n, p)
        weight = np.sqrt(self._alpha) ** np.arange(p - 1, -1, -1)
        Xhat, Yhat = weight * X, weight * Y
        self._A = Yhat @ np.linalg.pinv(Xhat)
        self._P = np.linalg.inv(Xhat @ Xhat.T) / self._alpha
        self._t += p
        if self._t >= 2 * max(self._m, self._n):
            self._ready = True

    def update(self, x: np.ndarray, y: np.ndarray):
        x, y = np.array(x).reshape(-1), np.array(y).reshape(-1)
        assert x.shape[0] == self._n
        assert y.shape[0] == self._m
        Px = self._P @ x
        gamma = 1.0 / (1 + x.T @ Px)
        self._A += np.outer(gamma * (y - self._A @ x), Px)
        self._P = (self._P - gamma * np.outer(Px, Px)) / self._alpha
        self._P = (self._P + self._P.T) / 2
        self._t += 1
        if self._t >= 2 * max(self._m, self._n):
            self._ready = True

    @property
    def M(self):
        if not self._ready:
            logger.warning("Model not ready!")
        return self._A

    @property
    def ready(self):
        return self._ready

# -------------------- Koopman Model -------------------- #

class KoopmanModel:
    def __init__(self, n_states=2, n_controls=1, n_observables=7, alpha=0.99):
        self.n_states = n_states
        self.n_controls = n_controls
        self.n_observables = n_observables
        self.alpha = alpha
        self.model = OnlineModel(n=n_observables + n_controls, m=n_observables, alpha=alpha)

    def lift_state(self, x):
        x1, x2 = x.flatten()
        return np.array([x1, x2, x1**2, x2**2, x1*x2, x1**3, x2**3])

    def initialize(self, X, U, X_next):
        Phi = np.array([np.concatenate([self.lift_state(x), u]) for x, u in zip(X.T, U.T)]).T
        Psi_next = np.array([self.lift_state(x_n) for x_n in X_next.T]).T
        self.model.initialize(Phi, Psi_next)

    def update(self, x, u, x_next):
        phi = np.concatenate([self.lift_state(x), u])
        psi_next = self.lift_state(x_next)
        self.model.update(phi, psi_next)

    def predict(self, x, u):
        phi = np.concatenate([self.lift_state(x), u])
        psi_next = self.model.M @ phi
        return psi_next[:self.n_states]  # Return only the state part

    @property
    def Theta(self):
        return self.model.M

    @property
    def A(self):
        return self.Theta[:, :self.n_observables]

    @property
    def B(self):
        return self.Theta[:, self.n_observables:]

# -------------------- Duffing System -------------------- #

def duffing_system(x, u, delta, alpha, beta):
    x1, x2 = x.flatten()
    dx1 = x2
    dx2 = -delta * x2 - alpha * x1 - beta * x1**3 + u
    return np.array([dx1, dx2])

# Simulation parameters
np.random.seed(42)
dt = 0.01
T = 30
N = int(T / dt)
time_array = np.linspace(0, T, N)

# System parameters
delta_1, alpha_1, beta_1 = 0.2, -1.0, 1.0
delta_2, alpha_2, beta_2 = 0.2, -0.5, 1.0
delta_3, alpha_3, beta_3 = 0.2, -1.0, 0.5
delta_4, alpha_4, beta_4 = 0.2, -0.5, 0.5
change_times = [10.0, 20.0, 25.0]

# -------------------- Data Collection -------------------- #

def generate_training_data(n_traj=500, steps=200, dt=0.01):
    X_all = []
    U_all = []
    X_next_all = []
    delta, alpha, beta = delta_1, alpha_1, beta_1  # Use initial parameters for training
    for _ in range(n_traj):
        x = np.random.uniform(-1, 1, 2)  # Random initial conditions
        u_traj = np.random.uniform(-0.5, 0.5, steps)  # Random control inputs
        x_traj = [x]
        for t in range(steps - 1):
            dx = duffing_system(x, u_traj[t], delta, alpha, beta)
            x_next = x + dx * dt
            x_traj.append(x_next)
            x = x_next
        x_traj = np.array(x_traj).T  # Shape: (2, steps)
        X_all.append(x_traj[:, :-1])  # States
        U_all.append(u_traj[:-1].reshape(1, -1))  # Controls
        X_next_all.append(x_traj[:, 1:])  # Next states
    return np.hstack(X_all), np.hstack(U_all), np.hstack(X_next_all)

# Collect training data
X_train, U_train, X_next_train = generate_training_data()

# Initialize Koopman model
koopman_model = KoopmanModel()
koopman_model.initialize(X_train, U_train, X_next_train)

# -------------------- Simulation and Control -------------------- #

x_array = np.zeros((2, N))
x = np.array([0.1, 0.0])  # Initial condition
x_array[:, 0] = x

# Storage for analysis
x_true = [x]
y_pred = []
residuals = []
error_norm = []
Theta_hist = []

# Control parameters (simplified LQR-like control)
R = 1.0
K = np.array([1.0, 0.5])  # LQR gains

# Simulation loop with online updates
for i in range(N - 1):
    t = time_array[i]
    
    # Update system parameters
    if t < change_times[0]:
        delta, alpha, beta = delta_1, alpha_1, beta_1
    elif t < change_times[1]:
        delta, alpha, beta = delta_2, alpha_2, beta_2
    elif t < change_times[2]:
        delta, alpha, beta = delta_3, alpha_3, beta_3
    else:
        delta, alpha, beta = delta_4, alpha_4, beta_4
    
    # Control input (simple tracking to zero for illustration)
    u = -K @ x  # Replace with more sophisticated control if needed
    u = np.array([u]) if np.isscalar(u) else u
    
    # True next state
    dx = duffing_system(x, u[0], delta, alpha, beta)
    x_next = x + dx * dt
    
    # Predict next state
    x_pred = koopman_model.predict(x, u)
    y_pred.append(x_pred)
    res = x_next - x_pred
    residuals.append(res)
    error_norm.append(np.linalg.norm(res))
    
    # Update Koopman model online
    koopman_model.update(x, u, x_next)
    Theta_hist.append(koopman_model.Theta.copy())
    
    # Update state
    x = x_next
    x_array[:, i + 1] = x
    x_true.append(x)

# Convert to arrays
x_true = np.array(x_true)
y_pred = np.array(y_pred)
residuals = np.array(residuals)
error_norm = np.array(error_norm)
Theta_hist = np.array(Theta_hist)

# -------------------- Visualization and Analysis -------------------- #

# 1. Theta evolution heatmap
time_points = [0.0, 10.0, 50.0, 55.0, 100.0]
time_indices = [int(t / dt) for t in time_points]
plt.figure(figsize=(15, 3))
for i, t_idx in enumerate(time_indices):
    if t_idx >= Theta_hist.shape[0]:
        t_idx = Theta_hist.shape[0] - 1
    plt.subplot(1, len(time_points), i + 1)
    plt.imshow(Theta_hist[t_idx], cmap='RdBu', aspect='auto')
    plt.colorbar()
    plt.title(f't = {time_points[i]}s')
plt.tight_layout()
plt.show()

# 2. State trajectories and residuals
plt.figure(figsize=(15, 10))
plt.subplot(321)
plt.plot(time_array, x_true[:, 0], label='True x1')
plt.plot(time_array[1:], y_pred[:, 0], '--', label='Pred x1')
for t in change_times:
    plt.axvline(t, color='r', linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('Position (x1)')
plt.legend()
plt.title('Position: True vs Predicted')

plt.subplot(323)
plt.plot(time_array[1:], residuals[:, 0], label='Residual x1')
for t in change_times:
    plt.axvline(t, color='r', linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('Residual x1')
plt.title('Position Residual')

plt.subplot(322)
plt.plot(time_array, x_true[:, 1], label='True x2')
plt.plot(time_array[1:], y_pred[:, 1], '--', label='Pred x2')
for t in change_times:
    plt.axvline(t, color='r', linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('Velocity (x2)')
plt.legend()
plt.title('Velocity: True vs Predicted')

plt.subplot(324)
plt.plot(time_array[1:], residuals[:, 1], label='Residual x2')
for t in change_times:
    plt.axvline(t, color='r', linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('Residual x2')
plt.title('Velocity Residual')

plt.subplot(325)
plt.plot(x_true[:, 0], x_true[:, 1], label='True Trajectory')
plt.plot(y_pred[:, 0], y_pred[:, 1], '--', label='Pred Trajectory')
plt.xlabel('Position (x1)')
plt.ylabel('Velocity (x2)')
plt.title('Phase Portrait')
plt.legend()

plt.subplot(326)
plt.plot(time_array[1:], error_norm)
for t in change_times:
    plt.axvline(t, color='r', linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('Error Norm')
plt.title('Prediction Error Norm Evolution')

plt.tight_layout()
plt.show()

# 3. Key parameter evolution
param_std = np.std(Theta_hist, axis=0)
top_n = 6
flat_idx = np.argsort(param_std.flatten())[-top_n:]
i_idx, j_idx = np.unravel_index(flat_idx, param_std.shape)
plt.figure(figsize=(12, 6))
for idx in range(top_n):
    i, j = i_idx[idx], j_idx[idx]
    plt.plot(time_array[1:], Theta_hist[:, i, j], label=f'Θ[{i},{j}]', linewidth=2)
for t in change_times:
    plt.axvline(t, color='r', linestyle='--')
plt.xlabel('Time (s)')
plt.ylabel('Parameter Value')
plt.title('Most Variable Parameters')
plt.legend()
plt.grid(True)
plt.show()

# 4. Performance metrics per stage
stages = [(0.0, 10.0), (10.0, 20.0), (20.0, 25.0), (25.0, 30.0)]
print("\nPerformance Metrics per Stage:")
print("-" * 50)
for i, (t_start, t_end) in enumerate(stages):
    mask = (time_array[1:] >= t_start) & (time_array[1:] < t_end)
    MAE = np.mean(np.abs(residuals[mask]))
    MSE = np.mean(residuals[mask]**2)
    print(f"Stage {i+1} ({t_start}s - {t_end}s):")
    print(f"MAE: {MAE:.6f}")
    print(f"MSE: {MSE:.6f}")
    print("-" * 50)

# 5. Phase space evolution
plt.figure(figsize=(12, 6))
colors = plt.cm.viridis(np.linspace(0, 1, len(stages)))
for i, (t_start, t_end) in enumerate(stages):
    mask = (time_array[:-1] >= t_start) & (time_array[:-1] < t_end)
    plt.plot(x_true[mask, 0], x_true[mask, 1], color=colors[i], label=f't={t_start:.1f}-{t_end:.1f}s')
plt.xlabel('Position (x1)')
plt.ylabel('Velocity (x2)')
plt.title('State Space Trajectory Evolution')
plt.legend()
plt.grid(True)
plt.show()