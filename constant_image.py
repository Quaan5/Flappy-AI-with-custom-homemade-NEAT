import pygame
from pathlib import Path

pygame.init()
WIDTH = 500
HEIGHT = 800

ASSET_DIR = Path(__file__).resolve().parent / "assets"
if not ASSET_DIR.is_dir():
    ASSET_DIR = Path(__file__).resolve().parent.parent / "assets"

bg_image = pygame.image.load(str(ASSET_DIR / "flappybirdbg.png"))
screen = pygame.display.set_mode((WIDTH, HEIGHT))
pygame.display.set_caption("flappy but ai")
bg_image = pygame.transform.scale(bg_image, (WIDTH, HEIGHT))

SPAWN_INTERVAL = 2500
SPAWN_PIPE = pygame.USEREVENT

GAP = 150
CAP_HEIGHT = 30
PIPE_WIDTH = 75
FPS = 60

SCREEN_SPEED = 100
SPEED = 120


INIT_X = 50
INIT_Y = 250

# this is math mf time
# dt = second that pass
# veloc and grav is rate like px/s
# so px/sec * sec = px changed
GRAVITY = 1140
JUMP_HEIGHT = 400
BIRD_SIZE = 35

bottom_pipe = pygame.image.load(str(ASSET_DIR / "green_pipe.png")).convert_alpha()

bottom_cap_org = bottom_pipe.subsurface((0, 0, bottom_pipe.get_width(), 180))
bottom_body_org = bottom_pipe.subsurface(
    (0, 200, bottom_pipe.get_width(), bottom_pipe.get_width() - 180)
)
top_body_org = pygame.transform.rotate(bottom_body_org, 180)

bottom_cap = pygame.transform.scale(bottom_cap_org, (75, 30))
top_cap = pygame.transform.rotate(bottom_cap, 180)

the_bird = pygame.image.load(str(ASSET_DIR / "flappybird.png"))
the_bird = pygame.transform.scale(the_bird, (BIRD_SIZE, BIRD_SIZE))
