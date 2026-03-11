# boids.py
import math
import random
import numpy as np
import pygame
from config import WIDTH, HEIGHT, GROUND_Y, MAX_SPEED, MAX_FORCE, SEPARATION_RANGE
from config import BOID_SIZE, FOOD_VALUE, MUTATION_RATE, ELITISM
from utils import distance, clamp

class Boid:
    """Individual bird with neural network control"""
    
    def __init__(self, x, y, genome=None):
        self.pos = np.array([float(x), float(y)], dtype=float)
        self.vel = np.array([
            random.uniform(-MAX_SPEED, MAX_SPEED),
            random.uniform(-MAX_SPEED, MAX_SPEED)
        ], dtype=float)
        self.acc = np.array([0.0, 0.0], dtype=float)
        
        # Normalize velocity
        speed = np.linalg.norm(self.vel)
        if speed > MAX_SPEED:
            self.vel = self.vel / speed * MAX_SPEED
        
        # Genome (evolved parameters)
        if genome is None:
            self.genome = {
                'vision_range': random.uniform(50, 200),
                'separation_weight': random.uniform(0.5, 2.0),
                'alignment_weight': random.uniform(0.5, 2.0),
                'cohesion_weight': random.uniform(0.5, 2.0),
                'tree_avoidance_weight': random.uniform(1.0, 3.0),
                'max_speed': random.uniform(3, 8),
                'turn_rate': random.uniform(0.05, 0.2),
                'food_attraction': random.uniform(0.5, 2.0)
            }
        else:
            self.genome = genome.copy()
        
        # State
        self.energy = 100.0
        self.age = 0
        self.alive = True
        self.trail = []  # For visual effect
        self.color = self._get_color()
        
    def _get_color(self):
        """Color based on genome (for visual differentiation)"""
        # Map vision range to color
        hue = (self.genome['vision_range'] - 50) / 150  # 0 to 1
        hue = max(0, min(1, hue))
        return (
            int(100 + 155 * hue),
            int(100 + 155 * (1 - hue)),
            int(200)
        )
    
    def update(self, boids, obstacles, food_sources):
        """Update boid position based on flocking rules"""
        if not self.alive:
            return
        
        self.age += 1
        self.energy -= 0.05  # Reduced metabolism
        
        # Store trail for visual effect
        self.trail.append(self.pos.copy())
        if len(self.trail) > 15:
            self.trail.pop(0)
        
        # Find nearby boids
        neighbors = []
        for b in boids:
            if b != self and b.alive:
                d = distance(self.pos, b.pos)
                if d < self.genome['vision_range']:
                    neighbors.append(b)
        
        # Calculate flocking forces
        separation = self._separation(neighbors)
        alignment = self._alignment(neighbors)
        cohesion = self._cohesion(neighbors)
        tree_avoid = self._avoid_obstacles(obstacles)
        food_attract = self._seek_food(food_sources)
        
        # Apply weights
        self.acc = (
            separation * self.genome['separation_weight'] +
            alignment * self.genome['alignment_weight'] +
            cohesion * self.genome['cohesion_weight'] +
            tree_avoid * self.genome['tree_avoidance_weight'] +
            food_attract * self.genome['food_attraction']
        )
        
        # Limit acceleration
        acc_mag = np.linalg.norm(self.acc)
        if acc_mag > MAX_FORCE:
            self.acc = self.acc / acc_mag * MAX_FORCE
        
        # Update velocity
        self.vel += self.acc
        speed = np.linalg.norm(self.vel)
        if speed > self.genome['max_speed']:
            self.vel = self.vel / speed * self.genome['max_speed']
        elif speed < 1.0 and len(neighbors) > 0:
            # Keep moving if there are neighbors
            self.vel = self.vel / speed * 1.0 if speed > 0 else self.vel
        
        self.pos += self.vel
        
        # Screen boundaries
        self._handle_boundaries()
        
        # Check if dead
        if self.energy <= 0:
            self.alive = False
    
    def _separation(self, neighbors):
        """Avoid crowding neighbors"""
        if not neighbors:
            return np.array([0.0, 0.0])
        
        steer = np.array([0.0, 0.0])
        count = 0
        
        for b in neighbors:
            d = distance(self.pos, b.pos)
            if d < SEPARATION_RANGE:
                diff = self.pos - b.pos
                if d > 0:
                    diff = diff / (d * d)  # Weight by inverse square distance
                steer += diff
                count += 1
        
        if count > 0:
            steer = steer / count
            if np.linalg.norm(steer) > 0:
                steer = steer / np.linalg.norm(steer) * MAX_SPEED - self.vel
        
        return steer
    
    def _alignment(self, neighbors):
        """Steer towards average heading of neighbors"""
        if not neighbors:
            return np.array([0.0, 0.0])
        
        avg_vel = np.array([0.0, 0.0])
        for b in neighbors:
            avg_vel += b.vel
        
        avg_vel = avg_vel / len(neighbors)
        if np.linalg.norm(avg_vel) > 0:
            avg_vel = avg_vel / np.linalg.norm(avg_vel) * MAX_SPEED
            return avg_vel - self.vel
        
        return np.array([0.0, 0.0])
    
    def _cohesion(self, neighbors):
        """Steer towards center of neighbors"""
        if not neighbors:
            return np.array([0.0, 0.0])
        
        center = np.array([0.0, 0.0])
        for b in neighbors:
            center += b.pos
        
        center = center / len(neighbors)
        desired = center - self.pos
        dist = np.linalg.norm(desired)
        
        if dist > 0:
            desired = desired / dist * MAX_SPEED
            return desired - self.vel
        
        return np.array([0.0, 0.0])
    
    def _avoid_obstacles(self, obstacles):
        """Avoid trees and other obstacles"""
        if not obstacles:
            return np.array([0.0, 0.0])
        
        steer = np.array([0.0, 0.0])
        
        for obs in obstacles:
            d = distance(self.pos, obs['pos'])
            if d < self.genome['vision_range'] and d < obs['radius'] + 50:
                diff = self.pos - obs['pos']
                if d > 0:
                    weight = (obs['radius'] + 50 - d) / (obs['radius'] + 50)
                    steer += diff / d * weight * 2
        
        if np.linalg.norm(steer) > 0:
            steer = steer / np.linalg.norm(steer) * MAX_SPEED - self.vel
        
        return steer
    
    def _seek_food(self, food_sources):
        """Steer towards nearest food"""
        if not food_sources:
            return np.array([0.0, 0.0])
        
        # Find closest food
        closest = None
        min_dist = float('inf')
        
        for food in food_sources:
            d = distance(self.pos, food.pos)
            if d < min_dist:
                min_dist = d
                closest = food
        
        if closest and min_dist < self.genome['vision_range']:
            desired = closest.pos - self.pos
            dist = np.linalg.norm(desired)
            if dist > 0:
                # Stronger attraction when hungry
                hunger_factor = max(0, 1 - self.energy / 100)
                desired = desired / dist * MAX_SPEED * (1 + hunger_factor)
                return desired - self.vel
        
        return np.array([0.0, 0.0])
    
    def _handle_boundaries(self):
        """Handle screen edges with soft boundaries"""
        margin = 50
        turn_factor = 0.5
        
        if self.pos[0] < margin:
            self.vel[0] += turn_factor
        elif self.pos[0] > WIDTH - margin:
            self.vel[0] -= turn_factor
        
        if self.pos[1] < margin:
            self.vel[1] += turn_factor
        elif self.pos[1] > GROUND_Y - margin:
            self.vel[1] -= turn_factor
        
        # Hard boundaries
        self.pos[0] = max(10, min(WIDTH - 10, self.pos[0]))
        self.pos[1] = max(10, min(GROUND_Y - 10, self.pos[1]))
    
    def eat(self, food):
        """Consume food"""
        self.energy += FOOD_VALUE
        self.energy = min(200, self.energy)
    
    def draw(self, screen, camera_offset=(0, 0)):
        """Draw boid with trail"""
        if not self.alive:
            return
        
        screen_pos = (int(self.pos[0] - camera_offset[0]), 
                     int(self.pos[1] - camera_offset[1]))
        
        # Draw trail with fading effect
        if len(self.trail) > 1:
            for i in range(len(self.trail) - 1):
                alpha = int(100 * (i / len(self.trail)))
                pos1 = (int(self.trail[i][0] - camera_offset[0]), 
                       int(self.trail[i][1] - camera_offset[1]))
                pos2 = (int(self.trail[i+1][0] - camera_offset[0]), 
                       int(self.trail[i+1][1] - camera_offset[1]))
                
                # Draw line directly with color and alpha (pygame expects RGB, not RGBA for line)
                color_with_alpha = (*self.color, alpha)
                pygame.draw.line(screen, color_with_alpha[:3], pos1, pos2, 2)
        
        # Draw boid as triangle
        if np.linalg.norm(self.vel) > 0.1:
            angle = math.atan2(self.vel[1], self.vel[0])
        else:
            angle = 0
        
        size = BOID_SIZE
        
        # Calculate triangle points
        p1 = (screen_pos[0] + size * math.cos(angle),
              screen_pos[1] + size * math.sin(angle))
        p2 = (screen_pos[0] + size * 0.5 * math.cos(angle + 2.2),
              screen_pos[1] + size * 0.5 * math.sin(angle + 2.2))
        p3 = (screen_pos[0] + size * 0.5 * math.cos(angle - 2.2),
              screen_pos[1] + size * 0.5 * math.sin(angle - 2.2))
        
        # Color based on energy with clamping
        energy_factor = max(0.3, min(1.0, self.energy / 100))  # Clamp between 0.3 and 1.0
        
        # Calculate and clamp color values
        r = int(self.color[0] * (0.5 + 0.5 * energy_factor))
        g = int(self.color[1] * (0.5 + 0.5 * energy_factor))
        b = int(self.color[2] * (0.5 + 0.5 * energy_factor))
        
        # Ensure colors are within valid range
        r = max(0, min(255, r))
        g = max(0, min(255, g))
        b = max(0, min(255, b))
        
        color = (r, g, b)
        
        # Draw the boid
        pygame.draw.polygon(screen, color, [p1, p2, p3])
        
        # Draw eye
        eye_pos = (screen_pos[0] + size * 0.6 * math.cos(angle),
                  screen_pos[1] + size * 0.6 * math.sin(angle))
        pygame.draw.circle(screen, (255, 255, 255), 
                          (int(eye_pos[0]), int(eye_pos[1])), 2)


class Food:
    """Food source for boids"""
    
    def __init__(self, x, y):
        self.pos = np.array([float(x), float(y)], dtype=float)
        self.energy = FOOD_VALUE
        self.age = 0
    
    def update(self):
        """Update food (pulsing effect)"""
        self.age += 1
    
    def draw(self, screen, camera_offset=(0, 0)):
        """Draw food with pulsing effect"""
        pulse = math.sin(self.age * 0.1) * 0.3 + 0.7
        size = 5 * pulse
        
        pos = (int(self.pos[0] - camera_offset[0]),
               int(self.pos[1] - camera_offset[1]))
        
        # Draw glow (simplified to avoid alpha issues)
        for i in range(3, 0, -1):
            glow_size = int(size * (1 + i * 0.3))
            # Use solid colors with decreasing brightness for glow effect
            brightness = 100 + 50 * i
            glow_color = (brightness, brightness//2, 50)
            pygame.draw.circle(screen, glow_color, pos, glow_size, 1)
        
        # Draw food
        pygame.draw.circle(screen, (255, 255, 100), pos, int(size))


class BoidPopulation:
    """Manages a population of boids with evolution"""
    
    def __init__(self, count):
        self.boids = []
        self.generation = 0
        self.best_fitness = 0
        self.fitness_history = []
        
        # Create initial population
        for _ in range(count):
            x = random.randint(100, WIDTH - 100)
            y = random.randint(100, GROUND_Y - 100)
            self.boids.append(Boid(x, y))
    
    def update(self, forest, food_sources):
        """Update all boids"""
        obstacles = forest.get_all_collision_objects()
        
        for boid in self.boids:
            if boid.alive:
                boid.update(self.boids, obstacles, food_sources)
                
                # Check food collisions
                for food in food_sources[:]:
                    if distance(boid.pos, food.pos) < 15:
                        boid.eat(food)
                        food_sources.remove(food)
    
    def calculate_fitness(self):
        """Calculate fitness for each boid"""
        fitnesses = []
        for boid in self.boids:
            if boid.alive:
                # Fitness based on survival time, energy, and exploration
                survival = min(boid.age / 2000, 1.0)  # Cap at 1.0
                energy_bonus = boid.energy / 200
                
                # Exploration (unique positions visited)
                if len(boid.trail) > 0:
                    positions = set([(int(p[0]/50), int(p[1]/50)) for p in boid.trail])
                    exploration = len(positions) / 50
                else:
                    exploration = 0
                
                fitness = survival + energy_bonus + exploration
                fitnesses.append(fitness)
            else:
                fitnesses.append(0)
        
        return fitnesses
    
    def evolve(self):
        """Create next generation using genetic algorithm"""
        if not self.boids:
            return
        
        fitnesses = self.calculate_fitness()
        
        # Track best
        best_idx = np.argmax(fitnesses)
        if fitnesses[best_idx] > self.best_fitness:
            self.best_fitness = fitnesses[best_idx]
        
        self.fitness_history.append(self.best_fitness)
        
        # Create next generation
        new_boids = []
        
        # Elitism: keep best individuals
        num_elite = max(1, int(ELITISM * len(self.boids)))
        elite_indices = np.argsort(fitnesses)[-num_elite:]
        
        for idx in elite_indices:
            if fitnesses[idx] > 0:
                # Clone elite
                new_boids.append(Boid(
                    random.randint(100, WIDTH - 100),
                    random.randint(100, GROUND_Y - 100),
                    self.boids[idx].genome.copy()
                ))
        
        # Fill rest with offspring
        while len(new_boids) < len(self.boids):
            # Tournament selection
            parent1 = self._tournament_select(fitnesses)
            parent2 = self._tournament_select(fitnesses)
            
            # Crossover
            child_genome = self._crossover(parent1.genome, parent2.genome)
            
            # Mutation
            child_genome = self._mutate(child_genome)
            
            # Create child
            x = random.randint(100, WIDTH - 100)
            y = random.randint(100, GROUND_Y - 100)
            new_boids.append(Boid(x, y, child_genome))
        
        self.boids = new_boids
        self.generation += 1
        
        print(f"Generation {self.generation}: Best Fitness = {self.best_fitness:.2f}")
    
    def _tournament_select(self, fitnesses, tournament_size=3):
        """Tournament selection"""
        indices = random.sample(range(len(self.boids)), 
                               min(tournament_size, len(self.boids)))
        best_idx = indices[0]
        for idx in indices[1:]:
            if fitnesses[idx] > fitnesses[best_idx]:
                best_idx = idx
        return self.boids[best_idx]
    
    def _crossover(self, genome1, genome2):
        """Uniform crossover"""
        child = {}
        for key in genome1:
            if random.random() < 0.5:
                child[key] = genome1[key]
            else:
                child[key] = genome2[key]
        return child
    
    def _mutate(self, genome):
        """Mutate genome with Gaussian noise"""
        mutated = genome.copy()
        for key in mutated:
            if random.random() < MUTATION_RATE:
                # Add Gaussian noise
                noise = random.gauss(0, 0.1)
                mutated[key] *= (1 + noise)
                # Clamp to reasonable ranges
                if 'vision' in key:
                    mutated[key] = clamp(mutated[key], 30, 300)
                elif 'weight' in key or 'attraction' in key:
                    mutated[key] = clamp(mutated[key], 0.1, 5.0)
                elif 'speed' in key:
                    mutated[key] = clamp(mutated[key], 2, 12)
                elif 'turn' in key:
                    mutated[key] = clamp(mutated[key], 0.01, 0.5)
        return mutated
    
    def draw(self, screen, camera_offset=(0, 0)):
        """Draw all boids"""
        for boid in self.boids:
            boid.draw(screen, camera_offset)