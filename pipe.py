import pygame
import random
from constant_image import (
    CAP_HEIGHT,
    GAP,
    PIPE_WIDTH,
    SPEED,
    bottom_body_org,
    bottom_cap,
    top_body_org,
    top_cap,
)


class Pipe:
    def __init__(self, x):
        self.x = x  # where the pipe spawn
        self.top_length = random.randrange(10, 451)

        self.bottom_cap_cord = self.top_length + GAP + CAP_HEIGHT  # top cord of the bottom_cap
        self.top_body = pygame.transform.scale(top_body_org, (PIPE_WIDTH, self.top_length))
        self.bottom_body = pygame.transform.scale(
            bottom_body_org, (PIPE_WIDTH, 720 - self.bottom_cap_cord - CAP_HEIGHT)
        )

        self.top_rect = pygame.Rect(self.x, 0, PIPE_WIDTH, self.top_length + CAP_HEIGHT)
        self.bottom_rect = pygame.Rect(
            self.x, self.top_length + CAP_HEIGHT + GAP, PIPE_WIDTH, 720 - self.bottom_cap_cord
        )

        self.score = True

    def draw(self, screen):
        screen.blit(self.top_body, (self.x, 0))
        screen.blit(top_cap, (self.x, self.top_length))

        screen.blit(bottom_cap, (self.x, self.bottom_cap_cord))
        screen.blit(self.bottom_body, (self.x, self.bottom_cap_cord + CAP_HEIGHT))

    def move(self, dt):
        self.x -= SPEED * dt
        self.top_rect.x -= SPEED * dt
        self.bottom_rect.x -= SPEED * dt

    def is_off_screen(self):
        return self.x <= -GAP

    def check_collison(self, bird_rect):
        return pygame.Rect.colliderect(bird_rect, self.top_rect) or pygame.Rect.colliderect(
            bird_rect, self.bottom_rect
        )

    def check_score(self, bird_rect):
        if bird_rect.x > self.x + PIPE_WIDTH and self.score:
            self.score = False
            return True
