import pygame
import pickle
from pathlib import Path

from pipe import Pipe
from constant_image import (
    BIRD_SIZE,
    CAP_HEIGHT,
    FPS,
    INIT_X,
    INIT_Y,
    PIPE_WIDTH,
    SPAWN_INTERVAL,
    SPAWN_PIPE,
    SPEED,
    WIDTH,
    bg_image,
    screen,
)
from bird import Bird
from custom_neat import Population
from fitness import fitness_delta

MODEL_PATH = Path(__file__).resolve().parent / "best_bird.pkl"
GEN = 0
STAT_FONT = pygame.font.Font("freesansbold.ttf", 24)


POP_SIZE = 100
NUM_INPUTS = 4
NUM_OUTPUTS = 1
FITNESS_THRESHOLD = 300
MAX_GEN = 50


def eval_genome(genomes):
    global GEN
    GEN += 1

    pygame.time.set_timer(SPAWN_PIPE, SPAWN_INTERVAL)
    birds = []

    for genome in genomes:
        genome.fitness = 0
        birds.append(Bird(INIT_X, INIT_Y))

    pipes = [Pipe(500)]
    bg_x = WIDTH
    score = 0
    clock = pygame.time.Clock()

    run = True
    while run and len(birds) > 0:
        dt = clock.tick(FPS) / 1000

        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                pygame.quit()
                raise SystemExit
            if event.type == SPAWN_PIPE:
                pipes.append(Pipe(500))

        # the pipe that the bird hasnt passed and is closest to
        pipe_idx = 0
        for i, p in enumerate(pipes):
            if INIT_X > p.x + PIPE_WIDTH:
                pipe_idx = i + 1
        if pipe_idx < len(pipes):
            pipe = pipes[pipe_idx]

            for i in range(len(birds)):
                # gets reward for every millisecond it stays alive
                bird = birds[i]
                genome = genomes[i]

                genome.fitness += fitness_delta(time_alive=dt)
                bird.fall(dt)

                bird_rect = bird.get_rect()
                input = [
                    pipe.x - bird_rect.x,
                    bird_rect.y - (pipe.top_length + CAP_HEIGHT),
                    pipe.bottom_rect.y - (bird_rect.y + BIRD_SIZE),
                    bird.veloc,
                ]

                output = genome.activate(input)
                if output[0] > 0.5:
                    bird.jump()

        for p in pipes:
            p.move(dt)

        # birds that get eliminated
        remain_birds = set()
        add_pipe = False
        remain_pipes = []

        for p in pipes:
            for i, bird in enumerate(birds):
                if p.check_collison(bird.get_rect()):
                    remain_birds.add(i)
            # if there are still birds left and it passes the pipe
            if birds and p.check_score(birds[0].get_rect()):
                add_pipe = True
            if p.is_off_screen():
                remain_pipes.append(p)

        for i in sorted(remain_birds, reverse=True):
            # just to remove elements from the end first
            genomes[i].fitness += fitness_delta(collided=True)
            birds.pop(i)
            genomes.pop(i)

        if add_pipe:
            score += 1
            for genome in genomes:
                genome.fitness += fitness_delta(passed_pipe=True)

        for p in remain_pipes:
            pipes.remove(p)

        bg_x = (bg_x - SPEED * dt) % WIDTH
        screen.blit(bg_image, (bg_x - WIDTH, 0))
        screen.blit(bg_image, (bg_x, 0))

        for p in pipes:
            p.draw(screen)
        for bird in birds:
            bird.draw(screen)

        info = STAT_FONT.render(f"Gen {GEN}   Alive {len(birds)}   Score {score}", True, "white")

        screen.blit(info, (10, 10))

        if genomes and max(g.fitness for g in genomes) >= FITNESS_THRESHOLD:
            break
        pygame.display.update()


def run():
    pop = Population(POP_SIZE, NUM_INPUTS, NUM_OUTPUTS)
    best_ever = None

    for _ in range(MAX_GEN):
        alive = list(pop.genomes)
        eval_genome(alive)

        # fitness lives on the genome objects, so the pop already has the scores
        best = max(pop.genomes, key=lambda g: g.fitness)
        print(f"Gen {GEN}: best fitness {best.fitness:.1f}, species {len(pop.species)}")

        if best_ever is None or best.fitness > best_ever.fitness:
            best_ever = best
            with MODEL_PATH.open("wb") as model_file:
                pickle.dump(best_ever, model_file)

        if best.fitness >= FITNESS_THRESHOLD:
            break

        pop.reproduce()

    print(f"Best fitness overall: {best_ever.fitness:.1f} (saved to {MODEL_PATH})")


if __name__ == "__main__":
    run()
