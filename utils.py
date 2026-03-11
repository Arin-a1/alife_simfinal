# utils.py
import math
import random
import numpy as np

def distance(p1, p2):
    """Euclidean distance between two points"""
    return math.sqrt((p1[0] - p2[0])**2 + (p1[1] - p2[1])**2)

def angle_to_vector(angle):
    """Convert angle in degrees to vector"""
    rad = math.radians(angle)
    return (math.cos(rad), math.sin(rad))

def vector_to_angle(v):
    """Convert vector to angle in degrees"""
    return math.degrees(math.atan2(v[1], v[0]))

def clamp(value, min_val, max_val):
    """Clamp value between min and max"""
    return max(min_val, min(value, max_val))

def lerp_color(color1, color2, t):
    """Linearly interpolate between two colors"""
    return (
        int(color1[0] + (color2[0] - color1[0]) * t),
        int(color1[1] + (color2[1] - color1[1]) * t),
        int(color1[2] + (color2[2] - color1[2]) * t)
    )

def gaussian_random(mean=0, std=1):
    """Generate Gaussian random number"""
    return random.gauss(mean, std)

def point_in_polygon(point, polygon):
    """Ray casting algorithm to check if point is inside polygon"""
    x, y = point
    n = len(polygon)
    inside = False
    
    p1x, p1y = polygon[0]
    for i in range(1, n + 1):
        p2x, p2y = polygon[i % n]
        if y > min(p1y, p2y):
            if y <= max(p1y, p2y):
                if x <= max(p1x, p2x):
                    if p1y != p2y:
                        xinters = (y - p1y) * (p2x - p1x) / (p2y - p1y) + p1x
                    if p1x == p2x or x <= xinters:
                        inside = not inside
        p1x, p1y = p2x, p2y
    
    return inside