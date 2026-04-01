import torch
import torch.nn as nn
import torch.optim as optim
import os
import random
from collections import deque

# ==========================================
# 💾 MEMÓRIA DA IA
# ==========================================
class ReplayMemory:
    def __init__(self, capacity=100_000):
        self.memory = deque(maxlen=capacity)

    def store(self, state, action, reward, next_state, done):
        self.memory.append((state, action, reward, next_state, done))

    def sample(self, batch_size=64):
        batch = random.sample(self.memory, batch_size)
        states, actions, rewards, next_states, dones = zip(*batch)
        return (list(states), list(actions), list(rewards), list(next_states), list(dones))

    def can_sample(self, batch_size=64):
        return len(self.memory) >= batch_size

    def __len__(self):
        return len(self.memory)

# ==========================================
# 🧠 O CÉREBRO (Rede Neural)
# ==========================================
class QNetwork(nn.Module):
    def __init__(self, input_size=11, hidden_size=256, output_size=3):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(input_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, hidden_size),
            nn.ReLU(),
            nn.Linear(hidden_size, output_size)
        )

    def forward(self, x):
        return self.network(x)

    def save(self, path="models/model_final.pth"):
        os.makedirs(os.path.dirname(path), exist_ok=True)
        torch.save(self.state_dict(), path)
        print(f"Modelo salvo em: {path}")

    def load(self, path="models/model_final.pth"):
        self.load_state_dict(torch.load(path))
        self.eval()
        print(f"Modelo carregado de: {path}")

# ==========================================
# 👨‍🏫 O PROFESSOR (Treinador)
# ==========================================
class Trainer:
    def __init__(self, model, lr=0.001, gamma=0.9):
        self.model = model
        self.gamma = gamma
        self.optimizer = optim.Adam(model.parameters(), lr=lr)
        self.loss_fn = nn.MSELoss()

    def train_step(self, states, actions, rewards, next_states, dones):
        states      = torch.tensor(states, dtype=torch.float)
        actions     = torch.tensor(actions, dtype=torch.long)
        rewards     = torch.tensor(rewards, dtype=torch.float)
        next_states = torch.tensor(next_states, dtype=torch.float)
        dones       = torch.tensor(dones, dtype=torch.bool)

        if states.dim() == 1:
            states      = states.unsqueeze(0)
            actions     = actions.unsqueeze(0)
            rewards     = rewards.unsqueeze(0)
            next_states = next_states.unsqueeze(0)
            dones       = dones.unsqueeze(0)

        q_previstos = self.model(states)
        q_ideais = q_previstos.clone()

        with torch.no_grad():
            q_proximos = self.model(next_states)

        for i in range(len(dones)):
            q_novo = rewards[i]
            if not dones[i]:
                q_novo = rewards[i] + self.gamma * torch.max(q_proximos[i])
            q_ideais[i][actions[i]] = q_novo

        loss = self.loss_fn(q_previstos, q_ideais)
        self.optimizer.zero_grad()
        loss.backward()
        self.optimizer.step()
        return loss.item()