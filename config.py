# config.py
import pygame

# Display
WIDTH, HEIGHT = 1200, 800
FPS = 60
BACKGROUND_COLOR = (20, 30, 40)  # Dark blueish night sky

# L-System Trees
TREE_COUNT = 15
TREE_MIN_DISTANCE = 150  # Minimum distance between trees
TREE_GROWTH_SPEED = 0.1  # How fast trees grow (0-1)
GROUND_Y = HEIGHT - 100   # Ground level

# Boids
BOID_COUNT = 30
BOID_SIZE = 8
MAX_SPEED = 5
MAX_FORCE = 0.2
VISION_RANGE = 100
SEPARATION_RANGE = 30

# Evolution
GENERATIONS = 50
MUTATION_RATE = 0.1
ELITISM = 0.2  # Keep top 20%

# Colors (for visual flair)
SUNSET_COLORS = [
    (255, 200, 100),  # Golden
    (255, 150, 100),  # Orange
    (200, 100, 150),  # Purple
    (100, 150, 200),  # Blue
]

# Food sources
FOOD_COUNT = 20
FOOD_VALUE = 10
FOOD_RESPAWN_TIME = 300  # Frames