# lsystem.py
import random
import math
import pygame
from config import WIDTH, GROUND_Y, SUNSET_COLORS, TREE_MIN_DISTANCE, TREE_GROWTH_SPEED
from utils import lerp_color, distance

class TreeNode:
    """Represents a single node in the tree structure"""
    def __init__(self, pos, angle, length, thickness, color):
        self.pos = pos
        self.angle = angle
        self.length = length
        self.thickness = thickness
        self.color = color
        self.children = []
        self.age = 0
        
    def grow(self, growth_factor):
        """Grow this node and its children"""
        self.age += growth_factor
        for child in self.children:
            child.grow(growth_factor)

class LSystemTree:
    """L-system tree generator with realistic growth patterns"""
    
    def __init__(self, x, y, seed=None):
        self.x = x
        self.y = y
        self.seed = seed if seed else random.randint(0, 10000)
        random.seed(self.seed)
        
        # Tree parameters
        self.trunk_length = random.uniform(40, 80)
        self.trunk_thickness = random.uniform(8, 15)
        self.branch_angle = random.uniform(20, 45)
        self.length_decay = random.uniform(0.6, 0.8)
        self.thickness_decay = random.uniform(0.5, 0.7)
        self.branch_probability = random.uniform(0.3, 0.7)
        self.max_depth = random.randint(3, 6)
        
        # Visual properties
        hue = random.uniform(0.8, 1.0)  # Warm colors
        self.base_color = (int(100 + 50 * hue), int(60 + 30 * hue), int(30 + 20 * hue))
        self.leaf_color = random.choice(SUNSET_COLORS)
        
        # Growth state
        self.growth = 0.0  # 0 to 1
        self.root = None
        self.generate()
        
    def generate(self):
        """Generate tree structure using stochastic L-system"""
        self.root = TreeNode(
            pos=(self.x, self.y),
            angle=-90,  # Point upward (0 = right, -90 = up)
            length=self.trunk_length,
            thickness=self.trunk_thickness,
            color=self.base_color
        )
        self._grow_branch(self.root, 0)
        
    def _grow_branch(self, node, depth):
        """Recursively grow branches from a node"""
        if depth >= self.max_depth:
            return
            
        # Calculate end position of current branch
        rad = math.radians(node.angle)
        end_x = node.pos[0] + node.length * math.cos(rad)
        end_y = node.pos[1] + node.length * math.sin(rad)
        
        # Number of child branches (0, 1, or 2)
        num_children = random.choices(
            [0, 1, 2], 
            weights=[0.2, 0.4, 0.4]
        )[0]
        
        for i in range(num_children):
            if random.random() < self.branch_probability:
                # Determine branch angle
                if num_children == 1:
                    angle_offset = random.uniform(-self.branch_angle, self.branch_angle)
                else:
                    angle_offset = self.branch_angle * (1 if i == 0 else -1)
                    angle_offset += random.uniform(-5, 5)
                
                child_angle = node.angle + angle_offset
                
                # Calculate branch properties
                child_length = node.length * self.length_decay * random.uniform(0.9, 1.1)
                child_thickness = node.thickness * self.thickness_decay
                
                # Color gets warmer/brighter toward leaves
                t = depth / self.max_depth
                child_color = lerp_color(self.base_color, self.leaf_color, t)
                
                child = TreeNode(
                    pos=(end_x, end_y),
                    angle=child_angle,
                    length=child_length,
                    thickness=max(1, child_thickness),
                    color=child_color
                )
                node.children.append(child)
                self._grow_branch(child, depth + 1)
    
    def update(self, dt):
        """Update tree growth"""
        self.growth = min(1.0, self.growth + dt * TREE_GROWTH_SPEED)
        if self.root:
            self.root.grow(self.growth)
    
    def draw(self, screen, camera_offset=(0, 0)):
        """Draw tree with current growth state"""
        if not self.root:
            return
            
        def draw_node(node, current_growth):
            if current_growth <= 0:
                return
                
            # Calculate actual length based on growth
            actual_length = node.length * current_growth
            actual_thickness = max(1, node.thickness * current_growth)
            
            # Calculate end position
            rad = math.radians(node.angle)
            end_x = node.pos[0] + actual_length * math.cos(rad)
            end_y = node.pos[1] + actual_length * math.sin(rad)
            
            # Apply camera offset
            start_pos = (int(node.pos[0] - camera_offset[0]), 
                        int(node.pos[1] - camera_offset[1]))
            end_pos = (int(end_x - camera_offset[0]), 
                      int(end_y - camera_offset[1]))
            
            # Draw branch
            pygame.draw.line(
                screen, 
                node.color,
                start_pos, 
                end_pos, 
                int(actual_thickness)
            )
            
            # Draw leaves at the end of final branches
            if len(node.children) == 0 and current_growth > 0.8:
                leaf_size = int(actual_thickness * 2)
                pygame.draw.circle(screen, self.leaf_color, 
                                 end_pos, leaf_size)
                # Add a second smaller leaf for detail
                leaf_pos2 = (end_pos[0] + random.randint(-5, 5), 
                            end_pos[1] + random.randint(-5, 5))
                pygame.draw.circle(screen, self.leaf_color, 
                                 leaf_pos2, leaf_size // 2)
            
            # Draw children with remaining growth
            remaining_growth = max(0, current_growth - 0.2)
            for child in node.children:
                draw_node(child, remaining_growth)
        
        draw_node(self.root, self.growth)
    
    def get_collision_objects(self):
        """Get collision objects (simplified as circles around trunk and major branches)"""
        objects = []
        
        def collect_collision_nodes(node, current_growth):
            if current_growth <= 0:
                return
                
            # Add circle at branch point for major branches
            if node.thickness > 3:  # Only major branches cause collisions
                objects.append({
                    'pos': node.pos,
                    'radius': node.thickness * current_growth * 0.8
                })
            
            # Recursively collect children
            remaining_growth = max(0, current_growth - 0.2)
            for child in node.children:
                collect_collision_nodes(child, remaining_growth)
        
        collect_collision_nodes(self.root, self.growth)
        return objects


class Forest:
    """Manages a collection of trees"""
    
    def __init__(self, tree_count):
        self.trees = []
        self.ground_y = GROUND_Y
        
        # Generate trees with minimum distance between them
        attempts = 0
        max_attempts = 1000
        
        while len(self.trees) < tree_count and attempts < max_attempts:
            x = random.randint(100, WIDTH - 100)
            y = self.ground_y - random.randint(0, 20)
            
            # Check distance from other trees
            valid = True
            for tree in self.trees:
                if distance((x, y), (tree.x, tree.y)) < TREE_MIN_DISTANCE:
                    valid = False
                    break
            
            if valid:
                self.trees.append(LSystemTree(x, y))
            
            attempts += 1
        
        # Sort by x position for drawing order
        self.trees.sort(key=lambda t: t.x)
    
    def update(self, dt):
        """Update all trees"""
        for tree in self.trees:
            tree.update(dt)
    
    def draw(self, screen, camera_offset=(0, 0)):
        """Draw all trees with depth sorting"""
        # Draw ground with gradient
        ground_rect = pygame.Rect(0 - camera_offset[0], 
                                  self.ground_y - camera_offset[1], 
                                  WIDTH + camera_offset[0] * 2, 100)
        
        # Create ground gradient
        for i in range(100):
            color = (20 + i//2, 40 + i//3, 10 + i//4)
            pygame.draw.line(screen, color, 
                           (ground_rect.x, ground_rect.y + i),
                           (ground_rect.x + ground_rect.width, ground_rect.y + i))
        
        # Draw trees (back to front based on y position for depth)
        for tree in sorted(self.trees, key=lambda t: t.y):
            tree.draw(screen, camera_offset)
    
    def get_all_collision_objects(self):
        """Get all collision objects for boids"""
        objects = []
        for tree in self.trees:
            objects.extend(tree.get_collision_objects())
        return objects