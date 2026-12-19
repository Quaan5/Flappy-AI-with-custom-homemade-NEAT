import pygame
import sys
import pickle
import os

from pipe import *
from constant_image import *
from bird import *

pygame.time.set_timer(SPAWN_PIPE, SPAWN_INTERVAL)

class Game:
    def __init__(self):
        self.font = pygame.font.Font('freesansbold.ttf', 32)    
        self.reset()
        
    def show_score(self, points, screen):
        point_text = self.font.render(str(points), True, "white")
        point_rect = point_text.get_rect(center=(WIDTH//2, HEIGHT//2 - 350))
        screen.blit(point_text, point_rect)


    def initial_state(self, screen):
        start_text = self.font.render("Click to start", True, "white")
        start_rect = start_text.get_rect(center=(WIDTH//2, HEIGHT//2 - 100))
        screen.blit(start_text, start_rect)

    def end_game(self, screen):
        end_text = self.font.render("Game Over", True, "white")
        end_rect = end_text.get_rect(center=(WIDTH//2, HEIGHT//2 - 100))

        add_text = self.font.render("Click to restart", True, "white")
        add_rect = add_text.get_rect(center=(WIDTH//2, HEIGHT//2 ))

        screen.blit(end_text, end_rect)
        screen.blit(add_text, add_rect)

    def reset(self):
        self.pipes = [] 
        self.flappy_bird = Bird(INIT_X, INIT_Y)

START = 0
PLAYING = 1 
END = 2 

with open("best_bird.pkl", "rb") as f:
    winner = pickle.load(f)

def main():
    state = START
    bg_x = WIDTH
    game = Game()
    points = 0 
    clock = pygame.time.Clock()
    while True:
        dt = clock.tick(FPS) / 1000 
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == SPAWN_PIPE and state == PLAYING:
                game.pipes.append(Pipe(500))
            if event.type == pygame.MOUSEBUTTONDOWN:
                if state == START:
                    state = PLAYING
                if state == END:
                    game.reset()
                    state = START
                    points = 0
                    bg_x = WIDTH
        if state == PLAYING:
            bg_x = (bg_x - SCREEN_SPEED * dt) % WIDTH
        screen.blit(bg_image, (bg_x - WIDTH, 0))
        screen.blit(bg_image, (bg_x,0)) 
        if state == PLAYING:
            alive_pipes = [] 
            for pipe in game.pipes:
                pipe.move(dt)

                if pipe.check_collison(game.flappy_bird.get_rect()):
                    state = END
                    
                if not pipe.is_off_screen():
                    alive_pipes.append(pipe)
                if pipe.check_score(game.flappy_bird.get_rect()):
                    points += 1 

            game.pipes = alive_pipes
            game.flappy_bird.fall(dt)

            pipe_idx = 0
            for i, p in enumerate(game.pipes):
                if INIT_X > p.x + PIPE_WIDTH:
                    pipe_idx = i + 1
            if pipe_idx < len(game.pipes):
                pipe = game.pipes[pipe_idx]

                bird_rect = game.flappy_bird.get_rect()
                input = [
                    pipe.x - bird_rect.x,
                    bird_rect.y - (pipe.top_length + CAP_HEIGHT),
                    pipe.bottom_rect.y - (bird_rect.y + BIRD_SIZE),
                    game.flappy_bird.veloc
                ]

                output = winner.activate(input)
                if output[0] > 0.5:
                    game.flappy_bird.jump()
                    
        for pipe in game.pipes:
            pipe.draw(screen)
        if state == START:
            game.initial_state(screen)
        if state == END:
            game.end_game(screen)

        game.flappy_bird.draw(screen)
        game.show_score(points, screen)
        pygame.display.update()

main()
import pygame
import sys
import neat
import pickle
import os

from pipe import *
from constant_image import *
from bird import *


pygame.time.set_timer(SPAWN_PIPE, SPAWN_INTERVAL)
class Game:
    def __init__(self):
        self.font = pygame.font.Font('freesansbold.ttf', 32)    
        self.reset()
        
    def show_score(self, points, screen):
        point_text = self.font.render(str(points), True, "white")
        point_rect = point_text.get_rect(center=(WIDTH//2, HEIGHT//2 - 350))
        screen.blit(point_text, point_rect)


    def initial_state(self, screen):
        start_text = self.font.render("Click to start", True, "white")
        start_rect = start_text.get_rect(center=(WIDTH//2, HEIGHT//2 - 100))
        screen.blit(start_text, start_rect)

    def end_game(self, screen):
        end_text = self.font.render("Game Over", True, "white")
        end_rect = end_text.get_rect(center=(WIDTH//2, HEIGHT//2 - 100))

        add_text = self.font.render("Click to restart", True, "white")
        add_rect = add_text.get_rect(center=(WIDTH//2, HEIGHT//2 ))

        screen.blit(end_text, end_rect)
        screen.blit(add_text, add_rect)

    def reset(self):
        self.pipes = [] 
        self.flappy_bird = Bird(INIT_X, INIT_Y)

START = 0
PLAYING = 1 
END = 2 

local_dir = os.path.dirname(os.path.abspath(__file__))
config_path = os.path.join(local_dir, "config_feedfoward.txt")

config = neat.config.Config(
    neat.DefaultGenome,
    neat.DefaultReproduction,
    neat.DefaultSpeciesSet,
    neat.DefaultStagnation,
    config_path
)

with open("best_gen.pkl", "rb") as f:
    winner = pickle.load(f)

net = neat.nn.FeedForwardNetwork.create(winner, config)

def main():
    state = START
    bg_x = WIDTH
    game = Game()
    points = 0 
    clock = pygame.time.Clock()
    while True:
        dt = clock.tick(FPS) / 1000 
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                sys.exit()
            if event.type == SPAWN_PIPE and state == PLAYING:
                game.pipes.append(Pipe(500))
            if event.type == pygame.MOUSEBUTTONDOWN:
                if state == START:
                    state = PLAYING
                if state == END:
                    game.reset()
                    state = START
                    points = 0
                    bg_x = WIDTH
        if state == PLAYING:
            bg_x = (bg_x - SCREEN_SPEED * dt) % WIDTH
        screen.blit(bg_image, (bg_x - WIDTH, 0))
        screen.blit(bg_image, (bg_x,0)) 
        if state == PLAYING:
            alive_pipes = [] 
            for pipe in game.pipes:
                pipe.move(dt)

                if pipe.check_collison(game.flappy_bird.get_rect()):
                    state = END
                    
                if not pipe.is_off_screen():
                    alive_pipes.append(pipe)
                if pipe.check_score(game.flappy_bird.get_rect()):
                    points += 1 

            game.pipes = alive_pipes
            game.flappy_bird.fall(dt)

            pipe_idx = 0
            for i, p in enumerate(game.pipes):
                if INIT_X > p.x + PIPE_WIDTH:
                    pipe_idx = i + 1
            if pipe_idx < len(game.pipes):
                pipe = game.pipes[pipe_idx]

                bird_rect = game.flappy_bird.get_rect()
                output = net.activate((
                    pipe.x - bird_rect.x,
                    bird_rect.y - (pipe.top_length + CAP_HEIGHT),
                    pipe.bottom_rect.y - (bird_rect.y + BIRD_SIZE),
                    game.flappy_bird.veloc
                ))

                if output[0] > 0.5:
                    game.flappy_bird.jump()
                    
        for pipe in game.pipes:
            pipe.draw(screen)
        if state == START:
            game.initial_state(screen)
        if state == END:
            game.end_game(screen)

        game.flappy_bird.draw(screen)
        game.show_score(points, screen)
        pygame.display.update()

main()
