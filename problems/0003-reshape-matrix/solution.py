import numpy as np

def reshape_matrix(a: list[list[int|float]], new_shape: tuple[int, int]) -> list[list[int|float]]:
    area = len(a) * len(a[0])
    rows, cols = new_shape[0], new_shape[1]
    if rows * cols != area:
        return []

    traversed = 0
    curI, curJ = 0, 0
    ans = [0] * rows
    for i in range(rows):
        ans[i] = [0] * cols
        for j in range(cols):
            ans[i][j] = a[curI][curJ]
            curJ += 1
            if curJ == len(a[0]):
                curI += 1
                curJ = 0
    return ans
        
            
    