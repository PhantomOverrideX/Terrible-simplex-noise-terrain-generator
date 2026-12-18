import numpy as np
import plotly.graph_objects as go

gradients = np.array([
    [1, 0],
    [-1, 0],
    [0, 1],
    [0, -1],
    [1, 1],
    [-1, 1],
    [1, -1],
    [-1, -1]
])

gradients = gradients / np.linalg.norm(
    gradients, axis=1
)[:, np.newaxis]

rng = np.random.default_rng(42)

permutation = rng.permutation(256)
permutation = np.concatenate([permutation, permutation])

def get_gradients(i, j):
    h = permutation[(i & 255) + permutation[j & 255]]
    h = h % len(gradients)

    return gradients[h]

def noise(x, y):
    global gradients

    #skewing
    F2 = (np.sqrt(3) - 1) / 2
    s = (x + y) * F2
    i = int(np.floor(x + s))
    j = int(np.floor(y + s))

    #unskewing
    G2 = (3 - np.sqrt(3)) / 6
    t = (i + j) * G2
    X0 = i - t
    Y0 = j - t

    #relative pos
    x0 = x - X0
    y0 = y - Y0

    #comp reliatve X and Y
    if x0 > y0:
        i1 = 1
        j1 = 0
    else:
        i1 = 0
        j1 = 1

    i2 = 1
    j2 = 1

    #dispacement
    x1 = x0 - i1 + G2
    y1 = y0 - j1 + G2

    x2 = x0 - i2 + 2 * G2
    y2 = y0 - j2 + 2 * G2

    #gradients
    gradient1 = get_gradients(i, j)
    gradient2 = get_gradients(i + i1, j + j1)
    gradient3 = get_gradients(i + i2, j + j2)

    #dot products
    n0 = np.dot(gradient1, [x0, y0])
    n1 = np.dot(gradient2, [x1, y1])
    n2 = np.dot(gradient3, [x2, y2])

    #attenuation
    t0 = 0.5 - x0**2 - y0**2
    t1 = 0.5 - x1**2 - y1**2
    t2 = 0.5 - x2**2 - y2**2

    if t0 > 0:
        n0 = t0**4 * n0
    else:
        n0 = 0

    if t1 > 0:
        n1 = t1**4 * n1
    else:
        n1 = 0

    if t2 > 0:
        n2 = t2**4 * n2
    else:
        n2 = 0

    #combine everything
    z = 70 * (n0 + n1 + n2)

    return z

x = np.linspace(0, 5, 400)
y = np.linspace(0, 5, 400)

X, Y = np.meshgrid(x, y)

Z = np.zeros(X.shape)

for row in range(X.shape[0]):
    for col in range(X.shape[1]):
        Z[row, col] = noise(X[row, col], Y[row, col])

fig = go.Figure(data=[
    go.Surface(x=X, y=Y, z=Z)
])

fig.show()