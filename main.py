# main.py
import pygame
import sys
import random
import numpy as np
from config import *
from lsystem import Forest
from boids import BoidPopulation, Food
import utils

# Initialize pygame
pygame.init()

class Camera:
    """Simple camera that follows the center of mass of boids"""
    
    def __init__(self, width, height):
        self.x = 0
        self.y = 0
        self.width = width
        self.height = height
        self.target = None
    
    def update(self, target_pos):
        """Update camera to follow target"""
        if target_pos is None or len(target_pos) == 0:
            return
            
        # Smooth following
        self.x += (target_pos[0] - self.width//2 - self.x) * 0.05
        self.y += (target_pos[1] - self.height//2 - self.y) * 0.05
        
        # Keep within bounds
        self.x = utils.clamp(self.x, 0, 2000 - self.width)
        self.y = utils.clamp(self.y, 0, GROUND_Y - self.height//2)
    
    def get_offset(self):
        """Get camera offset for drawing"""
        return (self.x, self.y)


class EvolutionVisualizer:
    """Visualizes evolution progress"""
    
    def __init__(self, screen, font):
        self.screen = screen
        self.font = font
        self.history = []
        self.generation = 0
    
    def update(self, fitness_history, generation):
        self.history = fitness_history
        self.generation = generation
    
    def draw(self):
        """Draw evolution graph"""
        if len(self.history) < 2:
            return
        
        # Draw background
        graph_rect = pygame.Rect(10, 10, 300, 100)
        pygame.draw.rect(self.screen, (30, 30, 30), graph_rect)
        pygame.draw.rect(self.screen, (100, 100, 100), graph_rect, 2)
        
        # Draw fitness line
        if len(self.history) > 1:
            max_fitness = max(self.history)
            min_fitness = min(self.history)
            if max_fitness - min_fitness < 0.1:
                max_fitness = min_fitness + 0.1
            
            points = []
            for i, fitness in enumerate(self.history):
                x = graph_rect.x + (i / (len(self.history) - 1)) * graph_rect.width
                y = graph_rect.y + graph_rect.height - (
                    (fitness - min_fitness) / (max_fitness - min_fitness) * graph_rect.height
                )
                points.append((int(x), int(y)))
            
            if len(points) > 1:
                pygame.draw.lines(self.screen, (0, 255, 0), False, points, 2)
        
        # Draw generation text
        text = self.font.render(f"Gen {self.generation}", True, (255, 255, 255))
        self.screen.blit(text, (20, 20))


def main():
    """Main simulation loop"""
    screen = pygame.display.set_mode((WIDTH, HEIGHT))
    pygame.display.set_caption("ALife: L-System Forest + Evolved Boids")
    clock = pygame.time.Clock()
    font = pygame.font.Font(None, 24)
    large_font = pygame.font.Font(None, 48)
    
    # Create world
    forest = Forest(TREE_COUNT)
    population = BoidPopulation(BOID_COUNT)
    camera = Camera(WIDTH, HEIGHT)
    visualizer = EvolutionVisualizer(screen, font)
    
    # Food sources
    food_sources = []
    food_timer = 0
    
    # Simulation state
    paused = False
    evolution_timer = 0
    generation_time = 2000  # Frames per generation (increased for better observation)
    current_fps = FPS  # Use the FPS from config
    
    # Main loop
    running = True
    while running:
        dt = clock.tick(current_fps) / 1000.0  # Delta time in seconds
        
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                running = False
            elif event.type == pygame.KEYDOWN:
                if event.key == pygame.K_SPACE:
                    paused = not paused
                elif event.key == pygame.K_e:
                    # Manual evolution trigger
                    if not paused:
                        population.evolve()
                elif event.key == pygame.K_r:
                    # Reset
                    forest = Forest(TREE_COUNT)
                    population = BoidPopulation(BOID_COUNT)
                    food_sources = []
                    evolution_timer = 0
                elif event.key == pygame.K_PLUS or event.key == pygame.K_EQUALS:
                    # Speed up
                    current_fps = min(120, current_fps + 10)
                elif event.key == pygame.K_MINUS:
                    # Slow down
                    current_fps = max(20, current_fps - 10)
        
        if not paused:
            # Update forest
            forest.update(dt)
            
            # Update food
            food_timer += 1
            if food_timer > FOOD_RESPAWN_TIME and len(food_sources) < FOOD_COUNT:
                x = random.randint(100, WIDTH - 100)
                y = random.randint(100, GROUND_Y - 100)
                food_sources.append(Food(x, y))
                food_timer = 0
            
            for food in food_sources[:]:  # Use slice copy for safe removal
                food.update()
            
            # Update boids
            population.update(forest, food_sources)
            
            # Check if all boids are dead
            if all(not b.alive for b in population.boids):
                population.evolve()
                # Create new food after evolution
                food_sources = []
            
            # Auto-evolution based on timer
            evolution_timer += 1
            if evolution_timer > generation_time:
                population.evolve()
                evolution_timer = 0
            
            # Update visualizer
            visualizer.update(population.fitness_history, population.generation)
            
            # Update camera to follow flock center
            alive_boids = [b for b in population.boids if b.alive]
            if alive_boids:
                center = np.mean([b.pos for b in alive_boids], axis=0)
                camera.update(center)
        
        # Draw everything
        screen.fill(BACKGROUND_COLOR)
        
        # Get camera offset
        camera_offset = camera.get_offset()
        
        # Draw forest (background)
        forest.draw(screen, camera_offset)
        
        # Draw food
        for food in food_sources:
            food.draw(screen, camera_offset)
        
        # Draw boids (foreground)
        population.draw(screen, camera_offset)
        
        # Draw UI
        visualizer.draw()
        
        # Draw stats
        alive_count = sum(1 for b in population.boids if b.alive)
        stats = [
            f"Generation: {population.generation}",
            f"Alive: {alive_count}/{len(population.boids)}",
            f"Food: {len(food_sources)}",
            f"Best Fitness: {population.best_fitness:.2f}",
            f"FPS: {int(clock.get_fps())}",
            "SPACE: Pause | E: Evolve | R: Reset | +/-: Speed"
        ]
        
        y_offset = 120
        for stat in stats:
            text = font.render(stat, True, (255, 255, 255))
            screen.blit(text, (20, y_offset))
            y_offset += 25
        
        if paused:
            pause_text = large_font.render("PAUSED", True, (255, 255, 255))
            text_rect = pause_text.get_rect(center=(WIDTH//2, HEIGHT//2))
            # Draw semi-transparent background
            s = pygame.Surface((WIDTH, HEIGHT), pygame.SRCALPHA)
            s.fill((0, 0, 0, 128))
            screen.blit(s, (0, 0))
            screen.blit(pause_text, text_rect)
        
        pygame.display.flip()
    
    pygame.quit()
    sys.exit()


if __name__ == "__main__":
    main()