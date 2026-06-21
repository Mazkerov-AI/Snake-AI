import os
import sys
import random
from collections import deque

import torch
import torch.nn as nn
import numpy as np

from config import Config


def build_q_network(config):
    if config.NETWORK_TYPE == "mlp":
        return MLP(config.MLP_INPUT, config.MLP_HIDDEN, config.MLP_HIDDEN2, config.MLP_OUTPUT)
    return DQN(config)


class MLP(nn.Module):
    def __init__(self, input_size, hidden_size, hidden_size2, output_size):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size2),
            nn.ReLU(),
            nn.Linear(hidden_size2, output_size),
        )

    def forward(self, x):
        return self.net(x)


class DQN(nn.Module):
    def __init__(self, config=None):
        super().__init__()
        if config is None:
            config = Config()
        self.conv1 = nn.Sequential(
            nn.Conv2d(3, config.CONV1, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.conv2 = nn.Sequential(
            nn.Conv2d(config.CONV1, config.CONV2, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.conv3 = nn.Sequential(
            nn.Conv2d(config.CONV2, config.CONV3, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.AdaptiveAvgPool2d((5, 5)),
        )
        self.fc = nn.Sequential(
            nn.Linear(config.CONV3 * 5 * 5, config.FC1),
            nn.ReLU(),
            nn.Linear(config.FC1, config.FC2),
        )

    def forward(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(0)
        x = self.conv1(x)
        x = self.conv2(x)
        x = self.conv3(x)
        x = x.reshape(x.size(0), -1)
        x = self.fc(x)
        return x

    def get_activations(self, x):
        if x.dim() == 3:
            x = x.unsqueeze(0)
        a1 = self.conv1(x)
        a2 = self.conv2(a1)
        a3 = self.conv3(a2)
        f = a3.reshape(a3.size(0), -1)
        q = self.fc(f)
        return a1, a2, q


class ReplayBuffer:
    def __init__(self, capacity=200000):
        self.buffer = deque(maxlen=capacity)

    def push(self, state, action, reward, next_state, done):
        self.buffer.append((state, action, reward, next_state, done))

    def sample(self, batch_size):
        batch = random.sample(self.buffer, batch_size)
        states = torch.from_numpy(np.array([t[0] for t in batch], dtype=np.float32))
        actions = torch.tensor([t[1] for t in batch], dtype=torch.long)
        rewards = torch.tensor([t[2] for t in batch], dtype=torch.float32)
        next_states = torch.from_numpy(np.array([t[3] for t in batch], dtype=np.float32))
        dones = torch.tensor([t[4] for t in batch], dtype=torch.float32)

        return states, actions, rewards, next_states, dones

    def __len__(self):
        return len(self.buffer)


class DQNAgent:
    def __init__(self, config=None, device=None):
        if config is None:
            config = Config()
        self.config = config
        self.gamma = config.GAMMA
        self.epsilon = config.EPSILON_START
        self.epsilon_start = config.EPSILON_START
        self.epsilon_end = config.EPSILON_END
        self.epsilon_decay = config.EPSILON_DECAY
        self.target_update = config.TARGET_UPDATE
        self.batch_size = config.BATCH_SIZE
        self.device = device if device else torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.is_mlp = config.NETWORK_TYPE == "mlp"
        self.num_actions = config.MLP_OUTPUT if self.is_mlp else config.FC2

        self.policy_net = build_q_network(config).to(self.device)
        self.target_net = build_q_network(config).to(self.device)
        self.target_net.load_state_dict(self.policy_net.state_dict())
        self.target_net.eval()

        self.optimizer = torch.optim.Adam(self.policy_net.parameters(), lr=config.LEARNING_RATE)
        self.loss_fn = nn.HuberLoss()

        self.replay_buffer = ReplayBuffer(capacity=config.BUFFER_CAPACITY)
        self.total_steps = 0

    def _preprocess(self, state):
        tensor = torch.from_numpy(state).float()
        if self.is_mlp:
            return tensor.unsqueeze(0).to(self.device)
        return tensor.permute(2, 0, 1).unsqueeze(0).to(self.device)

    def select_action(self, state, training=True):
        self.policy_net.eval()
        epsilon = self.epsilon if training else 0.0
        if random.random() < epsilon:
            return random.randrange(self.num_actions)

        with torch.no_grad():
            tensor = self._preprocess(state)
            q = self.policy_net(tensor)
            return q.argmax().item()

    def update_target_network(self):
        self.target_net.load_state_dict(self.policy_net.state_dict())

    def decay_epsilon(self):
        self.epsilon = max(
            self.epsilon_end,
            self.epsilon_start - (self.epsilon_start - self.epsilon_end) * self.total_steps / self.epsilon_decay,
        )

    def optimize_model(self, batch):
        self.policy_net.train()
        states, actions, rewards, next_states, dones = batch

        if self.is_mlp:
            pass
        else:
            states = states.permute(0, 3, 1, 2)
            next_states = next_states.permute(0, 3, 1, 2)

        states = states.to(self.device)
        actions = actions.to(self.device)
        rewards = rewards.to(self.device)
        next_states = next_states.to(self.device)
        dones = dones.to(self.device)

        current_q = self.policy_net(states).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            next_actions = self.policy_net(next_states).argmax(1, keepdim=True)
            next_q = self.target_net(next_states).gather(1, next_actions).squeeze(1)
            target = rewards + (1 - dones) * self.gamma * next_q

        loss = self.loss_fn(current_q, target)

        self.optimizer.zero_grad()
        loss.backward()
        torch.nn.utils.clip_grad_norm_(self.policy_net.parameters(), max_norm=1.0)
        self.optimizer.step()

        return loss.item()

    def save(self, path):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save({
            "policy_net": self.policy_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "epsilon": self.epsilon,
            "total_steps": self.total_steps,
        }, path)

    def load(self, path):
        data = torch.load(path, map_location=self.device)
        self.policy_net.load_state_dict(data["policy_net"])
        self.target_net.load_state_dict(data["target_net"])
        self.optimizer.load_state_dict(data["optimizer"])
        self.epsilon = data["epsilon"]
        self.total_steps = data["total_steps"]


if __name__ == "__main__":
    import pygame
    from snake_game import SnakeGame

    config = Config()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    agent = DQNAgent(config, device=device)

    model_path = "model/model.pth"
    if os.path.exists(model_path):
        agent.load(model_path)
        print(f"Loaded: {model_path}")
    else:
        print("No trained model. Use random actions.")

    use_mlp = agent.is_mlp
    game = SnakeGame(headless=False, speed=10)
    for ep in range(5):
        game.reset()
        state = game.get_state_mlp() if use_mlp else game.get_state()
        total = 0
        done = False
        while not done:
            for event in pygame.event.get():
                if event.type == pygame.QUIT:
                    game.close()
                    sys.exit()
            action = agent.select_action(state, training=False)
            state, reward, done = game.step(action, relative=use_mlp)
            total += reward
            game.render()
        print(f"Ep {ep+1}: R={total:.1f}, A={game.apples_eaten}")
    game.close()
