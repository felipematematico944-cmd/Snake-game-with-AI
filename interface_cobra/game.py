import pygame
import random
import argparse
import matplotlib.pyplot as plt

pygame.init()

# CONSTANTES DA PESSOA 1
SCREEN_SIZE = 400
CELL_SIZE = 20
FPS = 10
UP = 0; DOWN = 1; LEFT = 2; RIGHT = 3
ACTIONS = [UP, DOWN, LEFT, RIGHT]

# CORES DA PESSOA 5
BG_COLOR_1 = (170, 215, 81) # Verde claro
BG_COLOR_2 = (162, 209, 73) # Verde escuro
SNAKE_HEAD = (30, 100, 200) # Azul escuro
SNAKE_BODY = (60, 150, 255) # Azul claro
FOOD_COLOR = (230, 40, 40)  # Vermelho maçã
WHITE = (255, 255, 255)

# ==========================================
# ⚙️ LÓGICA DA PESSOA 1 (O Motor do Jogo)
# ==========================================
class SnakeEnv:
    def __init__(self):
        self.reset()

    def reset(self):
        self.snake = [(200, 200)]
        self.food = self._spawn_food()
        self.done = False
        self.score = 0
        self.frame_iteration = 0 # ⏱️ LINHA 1: Cria o relógio da fome
        return self.get_state()

    def step(self, action):
        if self.done:
            return self.get_state(), 0, True

        self.frame_iteration += 1 # ⏱️ LINHA 2: O relógio faz tic-tac a cada passo

        head_x, head_y = self.snake[0]

        if action == UP: new_head = (head_x, head_y - CELL_SIZE)
        elif action == DOWN: new_head = (head_x, head_y + CELL_SIZE)
        elif action == LEFT: new_head = (head_x - CELL_SIZE, head_y)
        elif action == RIGHT: new_head = (head_x + CELL_SIZE, head_y)

        # ⏱️ LINHA 3: A REGRA DA FOME (Se der 100 passos x Tamanho da cobra sem comer, morre)
        if self._collision(new_head) or self.frame_iteration > 100 * len(self.snake):
            self.done = True
            return self.get_state(), -10, True

        self.snake.insert(0, new_head)

        if new_head == self.food:
            self.food = self._spawn_food()
            self.score += 1
            reward = 10 
            self.frame_iteration = 0 # ⏱️ Zera o relógio quando ela come!
        else:
            self.snake.pop()
            reward = 0 

        return self.get_state(), reward, False

    def _collision(self, pos):
        x, y = pos
        hit_wall = x < 0 or x >= SCREEN_SIZE or y < 0 or y >= SCREEN_SIZE
        hit_self = pos in self.snake[1:]
        return hit_wall or hit_self

    def _spawn_food(self):
        return (
            random.randrange(0, SCREEN_SIZE, CELL_SIZE),
            random.randrange(0, SCREEN_SIZE, CELL_SIZE)
        )

    def get_state(self):
        return {
            "snake": list(self.snake),
            "food": self.food,
            "done": self.done
        }

# ==========================================
# 🎨 INTERFACE PREMIUM DA PESSOA 5
# ==========================================
class PremiumRenderer:
    def __init__(self):
        self.screen = pygame.display.set_mode((SCREEN_SIZE, SCREEN_SIZE))
        pygame.display.set_caption('Snake IA - Treinamento')
        self.clock = pygame.time.Clock()
        self.font = pygame.font.SysFont('arial', 24, bold=True)
        
        # Prepara o gráfico interativo Dark Mode
        plt.ion()
        self.fig, self.ax = plt.subplots(figsize=(8, 5))
        self.fig.canvas.manager.set_window_title('Painel de Aprendizado da IA')
        self.fig.patch.set_facecolor('#121212')
        self.ax.set_facecolor('#1e1e1e')

    def draw_checkerboard(self):
        self.screen.fill(BG_COLOR_1)
        for row in range(int(SCREEN_SIZE / CELL_SIZE)):
            for col in range(int(SCREEN_SIZE / CELL_SIZE)):
                if (row + col) % 2 == 0:
                    pygame.draw.rect(self.screen, BG_COLOR_2, 
                                     (col * CELL_SIZE, row * CELL_SIZE, CELL_SIZE, CELL_SIZE))

    def render(self, state, score):
        # Permite fechar a janela sem travar
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit

        self.draw_checkerboard()

        # Desenha a Comida
        food_x, food_y = state["food"]
        pygame.draw.circle(self.screen, FOOD_COLOR, 
                           (food_x + CELL_SIZE//2, food_y + CELL_SIZE//2), CELL_SIZE//2 - 2)

        # Desenha a Cobra
        for i, segment in enumerate(state["snake"]):
            color = SNAKE_HEAD if i == 0 else SNAKE_BODY
            rect = pygame.Rect(segment[0], segment[1], CELL_SIZE, CELL_SIZE)
            pygame.draw.rect(self.screen, color, rect, border_radius=4)

        # Placar
        text = self.font.render(f"Score: {score}", True, WHITE)
        shadow = self.font.render(f"Score: {score}", True, (0,0,0))
        self.screen.blit(shadow, [12, 12])
        self.screen.blit(text, [10, 10])

        pygame.display.update()
        self.clock.tick(FPS)

    def plot_stats(self, scores, mean_scores):
        """Atualiza o gráfico quando a IA morre"""
        self.ax.clear()
        
        self.ax.set_title('Evolução da Rede Neural', color='white', fontsize=14, pad=15)
        self.ax.set_xlabel('Episódios (Mortes da Cobra)', color='#aaaaaa', fontsize=10)
        self.ax.set_ylabel('Maçãs Comidas', color='#aaaaaa', fontsize=10)
        self.ax.tick_params(colors='#aaaaaa', labelsize=9)
        
        self.ax.spines['top'].set_visible(False)
        self.ax.spines['right'].set_visible(False)
        self.ax.spines['bottom'].set_color('#444444')
        self.ax.spines['left'].set_color('#444444')
        self.ax.grid(color='#333333', linestyle='--', alpha=0.5)

        self.ax.plot(scores, label='Score Atual', color='#00ffcc', alpha=0.5, linewidth=1.5)
        self.ax.fill_between(range(len(scores)), scores, color='#00ffcc', alpha=0.1)
        self.ax.plot(mean_scores, label='Média (100 eps)', color='#ff007f', linewidth=2.5)

        leg = self.ax.legend(loc='upper left', facecolor='#1e1e1e', edgecolor='#444444')
        for text in leg.get_texts():
            text.set_color("white")
            
        if len(scores) > 0:
            self.ax.text(len(scores)-1, scores[-1], f" {scores[-1]}", color='#00ffcc', fontsize=10)
        if len(mean_scores) > 0:
            self.ax.text(len(mean_scores)-1, mean_scores[-1], f" {round(mean_scores[-1], 1)}", color='#ff007f', fontsize=10, fontweight='bold')

        self.fig.tight_layout()
        plt.pause(0.01)

# ==========================================
# 🎮 CONTROLES E LOOP PRINCIPAL (Apenas para teste)
# ==========================================
class HumanController:
    def __init__(self):
        self.action = RIGHT

    def get_action(self, *args):
        for event in pygame.event.get():
            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_UP and self.action != DOWN: self.action = UP
                elif event.key == pygame.K_DOWN and self.action != UP: self.action = DOWN
                elif event.key == pygame.K_LEFT and self.action != RIGHT: self.action = LEFT
                elif event.key == pygame.K_RIGHT and self.action != LEFT: self.action = RIGHT
            elif event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
        return self.action

class RandomController:
    def get_action(self, state):
        return random.choice(ACTIONS)

def main(mode):
    env = SnakeEnv()
    renderer = PremiumRenderer()
    controller = HumanController() if mode == "human" else RandomController()
    state = env.reset()
    
    scores_historico = []
    medias_historico = []
    total_score = 0
    episodio = 0

    while True:
        action = controller.get_action(state)
        state, reward, done = env.step(action)
        
        renderer.render(state, env.score)

        if done:
            episodio += 1
            scores_historico.append(env.score)
            total_score += env.score
            medias_historico.append(total_score / episodio)
            
            renderer.plot_stats(scores_historico, medias_historico)
            
            state = env.reset()
            if mode == "human":
                controller.action = RIGHT

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--human", action="store_true", help="play as human")
    parser.add_argument("--random", action="store_true", help="random agent")
    args = parser.parse_args()

    mode = "human" if args.human else ("random" if args.random else "human")
    print(f"Modo de teste local: {mode}")
    main(mode)