import random
import numpy as np
import torch
import torch.nn as nn
from collections import deque


class QNetwork(nn.Module):
    """Simple MLP that maps a flattened observation to Q-values for each action."""

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Linear(128, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class DuelingQNetwork(nn.Module):
    """
    Dueling architecture: splits the network into two streams after shared layers.

      shared(s) → V(s)           scalar  — how good is this state regardless of action?
               → A(s, a)        vector  — how much better is action a than average?

    Q(s, a) = V(s) + A(s, a) − mean_a'[A(s, a')]

    Subtracting the mean advantage keeps the decomposition identifiable and
    prevents the value stream from being dominated by a single large advantage.
    """

    def __init__(self, obs_dim: int, n_actions: int):
        super().__init__()
        self.shared = nn.Sequential(
            nn.Linear(obs_dim, 128),
            nn.ReLU(),
            nn.Linear(128, 128),
            nn.ReLU(),
        )
        self.value_stream     = nn.Linear(128, 1)
        self.advantage_stream = nn.Linear(128, n_actions)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        features = self.shared(x)
        V = self.value_stream(features)                          # (B, 1)
        A = self.advantage_stream(features)                      # (B, n_actions)
        return V + A - A.mean(dim=1, keepdim=True)              # (B, n_actions)


class ReplayBuffer:
    """Fixed-size circular buffer for experience replay."""

    def __init__(self, capacity: int):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size: int):
        batch = random.sample(self.buffer, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (
            np.array(states, dtype=np.float32),
            np.array(actions, dtype=np.int64),
            np.array(rewards, dtype=np.float32),
            np.array(next_states, dtype=np.float32),
            np.array(dones, dtype=np.float32),
        )

    def __len__(self):
        return len(self.buffer)


class NStepBuffer:
    """
    Accumulates transitions and computes n-step returns before pushing
    to the main replay buffer.

    For a sequence of n transitions (s₀,a₀,r₀), …, (sₙ₋₁,aₙ₋₁,rₙ₋₁):
      G = r₀ + γr₁ + γ²r₂ + … + γⁿ⁻¹rₙ₋₁

    The stored transition is (s₀, a₀, G, sₙ, done_any).
    The caller then uses γⁿ·Q(sₙ) as the bootstrap instead of γ·Q(s₁),
    propagating credit n steps into the past at once.

    At episode end (done=True) the buffer is flushed with shorter horizons
    so no transition is lost.
    """

    def __init__(self, n: int, gamma: float):
        self.n     = n
        self.gamma = gamma
        self._buf  = deque()

    def push(self, state, action, reward, next_state, done):
        self._buf.append((state, action, reward, next_state, done))

    def _make(self, k: int):
        """Build the n-step transition using the first k elements in buffer."""
        state, action = self._buf[0][0], self._buf[0][1]
        G = 0.0
        for i in range(k):
            _, _, r, ns, d = self._buf[i]
            G += (self.gamma ** i) * r
            if d:
                return state, action, G, ns, True
        return state, action, G, self._buf[k - 1][3], self._buf[k - 1][4]

    def ready_transitions(self):
        """Yield completed n-step transitions (buffer full)."""
        while len(self._buf) >= self.n:
            yield self._make(self.n)
            self._buf.popleft()

    def flush(self):
        """Yield all remaining transitions at episode end (shorter horizons)."""
        while self._buf:
            yield self._make(len(self._buf))
            self._buf.popleft()


class DQNAgent:
    """
    DQN agent with experience replay, a target network, and optional n-step returns.

    Hyperparameters
    ---------------
    lr               : learning rate for Adam
    gamma            : discount factor
    epsilon_start    : initial exploration rate
    epsilon_end      : minimum exploration rate
    epsilon_decay    : number of learning steps to decay epsilon from start to end
    buffer_size      : replay buffer capacity
    batch_size       : mini-batch size for each gradient update
    target_update    : number of learning steps between target-network syncs
    n_steps          : n-step return horizon (1 = standard TD)
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.05,
        epsilon_decay: int = 10_000,
        buffer_size: int = 50_000,
        batch_size: int = 64,
        target_update: int = 500,
        n_steps: int = 1,
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.n_steps = n_steps
        self.gamma_n = gamma ** n_steps   # used in the Bellman target
        self.epsilon = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.batch_size = batch_size
        self.target_update = target_update
        self.learn_steps = 0

        self.q_net = QNetwork(obs_dim, n_actions)
        self.target_net = QNetwork(obs_dim, n_actions)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.q_net.parameters(), lr=lr)
        self.buffer = ReplayBuffer(buffer_size)
        self.nstep_buf = NStepBuffer(n_steps, gamma)

    # ------------------------------------------------------------------
    # Action selection
    # ------------------------------------------------------------------

    def select_action(self, state: np.ndarray) -> int:
        """Epsilon-greedy action selection (used during training)."""
        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)
        return self.greedy_action(state)

    def greedy_action(self, state: np.ndarray) -> int:
        """Pure greedy action selection (used during evaluation)."""
        with torch.no_grad():
            state_t = torch.FloatTensor(state).unsqueeze(0)
            return self.q_net(state_t).argmax(1).item()

    # ------------------------------------------------------------------
    # Memory & learning
    # ------------------------------------------------------------------

    def store(self, state, action, reward, next_state, done):
        self.nstep_buf.push(state, action, reward, next_state, done)
        for t in self.nstep_buf.ready_transitions():
            self.buffer.push(*t)
        if done:
            for t in self.nstep_buf.flush():
                self.buffer.push(*t)

    def learn(self):
        """Sample a mini-batch and perform one gradient-descent step."""
        if len(self.buffer) < self.batch_size:
            return

        self.learn_steps += 1

        # Linear epsilon decay
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon - (1.0 - self.epsilon_end) / self.epsilon_decay,
        )

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states_t      = torch.FloatTensor(states)
        actions_t     = torch.LongTensor(actions).unsqueeze(1)
        rewards_t     = torch.FloatTensor(rewards).unsqueeze(1)
        next_states_t = torch.FloatTensor(next_states)
        dones_t       = torch.FloatTensor(dones).unsqueeze(1)

        # Q(s, a)
        q_values = self.q_net(states_t).gather(1, actions_t)

        # Target: G_n + γⁿ * max_a' Q_target(sₙ, a') * (1 - done)
        # rewards_t already contains the n-step return G_n from NStepBuffer
        with torch.no_grad():
            next_q   = self.target_net(next_states_t).max(1, keepdim=True)[0]
            target_q = rewards_t + self.gamma_n * next_q * (1 - dones_t)

        loss = nn.functional.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        # Sync target network periodically
        if self.learn_steps % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())

    # ------------------------------------------------------------------
    # Persistence
    # ------------------------------------------------------------------

    def save(self, path: str):
        torch.save(
            {
                "q_net":     self.q_net.state_dict(),
                "optimizer": self.optimizer.state_dict(),
                "epsilon":   self.epsilon,
                "steps":     self.learn_steps,
            },
            path,
        )

    def load(self, path: str):
        checkpoint = torch.load(path, map_location="cpu")
        self.q_net.load_state_dict(checkpoint["q_net"])
        self.target_net.load_state_dict(checkpoint["q_net"])
        self.epsilon    = checkpoint.get("epsilon", self.epsilon_end)
        self.learn_steps = checkpoint.get("steps", 0)


class DuelingDDQNAgent(DQNAgent):
    """
    Dueling Double DQN — two improvements over vanilla DQN:

    1. Dueling architecture (DuelingQNetwork):
       Separates V(s) from A(s,a) so the agent can learn how good a state is
       independently of which action to take.  This helps when many actions
       are equivalent (e.g. open highway), reducing spurious oscillation.

    2. Double DQN target:
       Vanilla DQN uses the target network both to SELECT and EVALUATE the
       next action, causing an overestimation bias.  Double DQN decouples these:
         - online network   → selects the best next action
         - target network   → evaluates that action's Q-value
       This reduces overestimation and leads to more stable learning.

    Everything else (replay buffer, epsilon-greedy, target sync, save/load)
    is inherited unchanged from DQNAgent.
    """

    def __init__(self, obs_dim: int, n_actions: int, **kwargs):
        super().__init__(obs_dim, n_actions, **kwargs)
        # Replace plain Q-networks with dueling ones (same interface)
        self.q_net      = DuelingQNetwork(obs_dim, n_actions)
        self.target_net = DuelingQNetwork(obs_dim, n_actions)
        self.target_net.load_state_dict(self.q_net.state_dict())
        self.target_net.eval()
        self.optimizer  = torch.optim.Adam(self.q_net.parameters(), lr=kwargs.get("lr", 1e-3))

    def learn(self):
        """Double DQN loss with the dueling network."""
        if len(self.buffer) < self.batch_size:
            return

        self.learn_steps += 1

        self.epsilon = max(
            self.epsilon_end,
            self.epsilon - (1.0 - self.epsilon_end) / self.epsilon_decay,
        )

        states, actions, rewards, next_states, dones = self.buffer.sample(self.batch_size)

        states_t      = torch.FloatTensor(states)
        actions_t     = torch.LongTensor(actions).unsqueeze(1)
        rewards_t     = torch.FloatTensor(rewards).unsqueeze(1)
        next_states_t = torch.FloatTensor(next_states)
        dones_t       = torch.FloatTensor(dones).unsqueeze(1)

        # Q(s, a)
        q_values = self.q_net(states_t).gather(1, actions_t)

        # Double DQN target:
        #   online net  → argmax (which action is best?)
        #   target net  → Q-value of that action (how good is it?)
        with torch.no_grad():
            best_actions = self.q_net(next_states_t).argmax(1, keepdim=True)
            next_q       = self.target_net(next_states_t).gather(1, best_actions)
            target_q     = rewards_t + self.gamma * next_q * (1 - dones_t)

        loss = nn.functional.mse_loss(q_values, target_q)

        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()

        if self.learn_steps % self.target_update == 0:
            self.target_net.load_state_dict(self.q_net.state_dict())
