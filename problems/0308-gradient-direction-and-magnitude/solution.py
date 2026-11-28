import numpy as np
import math

def gradient_direction_magnitude(gradient: list) -> dict:
    """
    Calculate the magnitude and direction of a gradient vector.
    
    Args:
        gradient: A list representing the gradient vector
    
    Returns:
        Dictionary containing:
        - magnitude: The L2 norm of the gradient
        - direction: Unit vector in direction of steepest ascent
        - descent_direction: Unit vector in direction of steepest descent
    """
    # Your code here
    magnitude = 0
    for num in gradient:
        magnitude += num ** 2
    magnitude = math.sqrt(magnitude)
    direction = [0] * len(gradient)
    descent = [0] * len(gradient)
    for i in range(len(gradient)):
        if magnitude != 0:
            direction[i] = gradient[i] / magnitude
        else:
            direction[i] = 0
        descent[i] = -1 * direction[i]
    return {
        "magnitude": magnitude, 
        "direction": direction,
        "descent_direction": descent
        }