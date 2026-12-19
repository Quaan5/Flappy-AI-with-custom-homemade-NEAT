from constant_image import *

class Bird:
    def __init__(self, pos_x, pos_y):
        self.rect = the_bird.get_rect(topleft=(pos_x, pos_y))

        self.veloc = 0
        self.grav = GRAVITY

    def draw(self, screen):
        screen.blit(the_bird, self.rect)

    def jump(self):
        self.veloc = JUMP_HEIGHT

    def fall(self, dt):
        self.veloc -= self.grav * dt
        self.rect.y -= self.veloc * dt  

        self.rect.y = min(self.rect.y, 685)
        self.rect.y = max(self.rect.y, 0)

    def get_rect(self):
        return self.rect

    
    
        