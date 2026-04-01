import random
import numpy as np
import pygame
import torch
from game import SnakeEnv, PremiumRenderer, CELL_SIZE, UP, DOWN, LEFT, RIGHT
from model import ReplayMemory, QNetwork, Trainer

class Agent:
    def __init__(self):
        # Pessoa 3: Inicializando o cérebro
        self.model = QNetwork()
        self.trainer = Trainer(self.model)
        self.memory = ReplayMemory()
        
        # Pessoa 4: Configurações de aprendizado (Epsilon-Greedy)
        self.n_games = 0
        self.epsilon = 80 # Controla a taxa de exploração (aleatoriedade)

    # ==========================================
    # 👁️ OS OLHOS DA IA (Pessoa 2)
    # ==========================================
    def get_state(self, env):
        head = env.snake[0]
        
        # Pontos ao redor da cabeça
        point_l = (head[0] - CELL_SIZE, head[1])
        point_r = (head[0] + CELL_SIZE, head[1])
        point_u = (head[0], head[1] - CELL_SIZE)
        point_d = (head[0], head[1] + CELL_SIZE)
        
        # Direção atual
        dir_l = env.snake[0][0] < env.snake[1][0] if len(env.snake) > 1 else False
        dir_r = env.snake[0][0] > env.snake[1][0] if len(env.snake) > 1 else True # Começa direita
        dir_u = env.snake[0][1] < env.snake[1][1] if len(env.snake) > 1 else False
        dir_d = env.snake[0][1] > env.snake[1][1] if len(env.snake) > 1 else False

        # Sensores (11 valores booleanos)
        state = [
            # 1. Perigo Reta
            (dir_r and env._collision(point_r)) or 
            (dir_l and env._collision(point_l)) or 
            (dir_u and env._collision(point_u)) or 
            (dir_d and env._collision(point_d)),

            # 2. Perigo Direita
            (dir_u and env._collision(point_r)) or 
            (dir_d and env._collision(point_l)) or 
            (dir_l and env._collision(point_u)) or 
            (dir_r and env._collision(point_d)),

            # 3. Perigo Esquerda
            (dir_d and env._collision(point_r)) or 
            (dir_u and env._collision(point_l)) or 
            (dir_r and env._collision(point_u)) or 
            (dir_l and env._collision(point_d)),
            
            # 4. Direção de movimento
            dir_l, dir_r, dir_u, dir_d,
            
            # 5. Localização da comida
            env.food[0] < env.snake[0][0],  # Comida tá pra Esquerda
            env.food[0] > env.snake[0][0],  # Comida tá pra Direita
            env.food[1] < env.snake[0][1],  # Comida tá pra Cima
            env.food[1] > env.snake[0][1]   # Comida tá pra Baixo
        ]

        # Converte True/False para 1/0
        return np.array(state, dtype=int)

    # ==========================================
    # 🎮 A TOMADA DE DECISÃO (Pessoa 4)
    # ==========================================
    def get_action(self, state, current_dir):
        # Epsilon diminui conforme a cobra joga mais partidas
        self.epsilon = 201 - self.n_games
        final_move = 0 # 0=Reta, 1=Direita, 2=Esquerda
        
        # Exploração: Movimento Aleatório (Sorteio)
        if random.randint(0, 200) < self.epsilon:
            final_move = random.randint(0, 2)
        # Exploração: Usa a Rede Neural
        else:
            state_tensor = torch.tensor(state, dtype=torch.float)
            prediction = self.model(state_tensor) # Pede pro modelo adivinhar
            final_move = torch.argmax(prediction).item() # Pega a ação com maior nota

        # Traduz (Reta, Dir, Esq) para (Cima, Baixo, Esq, Dir) do jogo
        clock_wise = [RIGHT, DOWN, LEFT, UP]
        idx = clock_wise.index(current_dir)
        
        if final_move == 0: new_dir = clock_wise[idx] # Reta
        elif final_move == 1: new_dir = clock_wise[(idx + 1) % 4] # Curva Direita
        else: new_dir = clock_wise[(idx - 1) % 4] # Curva Esquerda

        return new_dir, final_move

    def get_current_dir(self, env):
        if len(env.snake) == 1: return RIGHT
        dx = env.snake[0][0] - env.snake[1][0]
        dy = env.snake[0][1] - env.snake[1][1]
        if dx > 0: return RIGHT
        if dx < 0: return LEFT
        if dy > 0: return DOWN
        return UP

# ==========================================
# 🚀 LOOP DE TREINAMENTO PRINCIPAL (Pessoa 4)
# ==========================================
# ==========================================
# 🚀 LOOP DE TREINAMENTO PRINCIPAL (Pessoa 4)
# ==========================================
def train():
    scores_historico = []
    medias_historico = []
    total_score = 0
    record = 0
    
    agent = Agent()
    env = SnakeEnv()
    renderer = PremiumRenderer()

    # Deixa o jogo muito mais rápido para a IA aprender depressa
    global FPS
    import game
    game.FPS = 80 

    while True:
        # Pega o estado atual (Os olhos da IA)
        state_old = agent.get_state(env)
        current_dir = agent.get_current_dir(env)
        
        # Decide o movimento
        action, action_index = agent.get_action(state_old, current_dir)
        
        # Executa no jogo
        _, reward, done = env.step(action)
        
        # Pega o novo estado após o movimento
        state_new = agent.get_state(env)
        
        # Treina a memória curta (passo atual)
        agent.trainer.train_step(state_old, action_index, reward, state_new, done)
        
        # Salva na memória longa
        agent.memory.store(state_old, action_index, reward, state_new, done)
        
        # Atualiza a tela
        renderer.render({"snake": env.snake, "food": env.food}, env.score)

        if done:
            # CORREÇÃO: Salva a pontuação ANTES de resetar o jogo!
            score_final = env.score
            
            env.reset()
            agent.n_games += 1
            
            if agent.memory.can_sample():
                states, actions, rewards, next_states, dones = agent.memory.sample()
                agent.trainer.train_step(states, actions, rewards, next_states, dones)

            if score_final > record:
                record = score_final
                agent.model.save() # Salva a IA se ela bater um recorde!

            print(f'Game {agent.n_games} | Score: {score_final} | Record: {record}')
            
            # Atualiza Gráfico com a pontuação real
            scores_historico.append(score_final)
            total_score += score_final
            mean_score = total_score / agent.n_games
            medias_historico.append(mean_score)
            renderer.plot_stats(scores_historico, medias_historico)

if __name__ == '__main__':
    train()