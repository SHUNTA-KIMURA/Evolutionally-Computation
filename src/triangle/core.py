"""Small CPU renderer, GA and one-step REINFORCE baseline.

A policy action is the complete triangle genome. Episodes have one step;
this is a contextual-bandit form of RLHF, not a sequential drawing agent.
"""
from pathlib import Path
import hashlib
import json
import os
import tempfile

import numpy as np
from PIL import Image, ImageDraw, ImageOps


def atomic_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + '.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2), encoding='utf-8')
    tmp.replace(path)


def load_target(path, size=64):
    with Image.open(path) as raw:
        image = ImageOps.exif_transpose(raw).convert('RGBA')
        bg = Image.new('RGBA', image.size, 'white')
        image = Image.alpha_composite(bg, image).convert('RGB')
        image.thumbnail((size, size), Image.Resampling.LANCZOS)
        return image.copy()


def target_hash(image):
    return hashlib.sha256(str(image.size).encode() + image.tobytes()).hexdigest()


def render(genome, target):
    """Latent genes -> vertices, RGB, alpha. Draw order is part of genome."""
    genes = 1 / (1 + np.exp(-np.clip(np.asarray(genome), -30, 30)))
    color = tuple(np.asarray(target).mean(axis=(0, 1)).astype(int))
    canvas = Image.new('RGBA', target.size, color + (255,))
    scale = np.array([target.width - 1, target.height - 1])
    for g in genes:
        layer = Image.new('RGBA', target.size)
        points = [tuple(p) for p in (g[:6].reshape(3, 2) * scale)]
        rgba = tuple((g[6:9] * 255).astype(int)) + (int((.15 + .8 * g[9]) * 255),)
        ImageDraw.Draw(layer).polygon(points, fill=rgba)
        canvas = Image.alpha_composite(canvas, layer)
    return canvas.convert('RGB')


def quality(genome, target):
    a = np.asarray(render(genome, target), dtype=float) / 255
    b = np.asarray(target, dtype=float) / 255
    return float(1 - np.abs(a - b).mean())


def features(genome, target):
    """Deliberately small reward model: color layout and reconstruction features."""
    image = render(genome, target)
    a = np.asarray(image, dtype=float) / 255
    b = np.asarray(target, dtype=float) / 255
    edge_error = sum(np.abs(np.diff(a, axis=k) - np.diff(b, axis=k)).mean() for k in (0, 1)) / 2
    small = np.asarray(image.resize((8, 8), Image.Resampling.BOX), dtype=float).ravel() / 255
    return np.r_[1 - np.abs(a - b).mean(), 1 - ((a - b) ** 2).mean(), 1 - edge_error, small]


def initial_population(rng, count, triangles, target=None):
    if target is None:
        return rng.normal(0, 1.5, (count, triangles, 10))
    if triangles >= 8 and triangles % 2 == 0:
        return adaptive_population(rng, count, triangles, target)
    # Image-aware low-poly seeds make human comparisons useful before lengthy GA
    # runs. Each grid cell supplies two triangles; all methods share this start.
    cells = int(np.ceil(triangles / 2))
    rows = max(1, int(np.sqrt(cells)))
    columns = int(np.ceil(cells / rows))
    pixels = np.asarray(target, dtype=float) / 255
    result = []
    for _ in range(count):
        points = np.stack(np.meshgrid(np.linspace(0, 1, columns + 1),
                                      np.linspace(0, 1, rows + 1)), axis=-1)
        jitter = rng.uniform(-.18, .18, points.shape) / [columns, rows]
        jitter[0, :, 1] = jitter[-1, :, 1] = 0
        jitter[:, 0, 0] = jitter[:, -1, 0] = 0
        points = np.clip(points + jitter, 0, 1)
        genes = []
        for r in range(rows):
            for c in range(columns):
                p, q, t, u = points[r, c], points[r, c+1], points[r+1, c], points[r+1, c+1]
                pieces = [(p, q, u), (p, u, t)] if rng.random() < .5 else [(p, q, t), (q, u, t)]
                for vertices in pieces:
                    vertices = np.asarray(vertices)
                    mask = Image.new('L', target.size)
                    poly = [tuple(v) for v in vertices * [target.width-1, target.height-1]]
                    ImageDraw.Draw(mask).polygon(poly, fill=255)
                    selected = pixels[np.asarray(mask) > 0]
                    color = selected.mean(axis=0) if len(selected) else pixels.mean(axis=(0, 1))
                    values = np.r_[vertices.ravel(), color + rng.normal(0, .02, 3), .94]
                    values = np.clip(values, .001, .999)
                    genes.append(np.log(values / (1 - values)))
        result.append(genes[:triangles])
    return np.asarray(result)


def adaptive_population(rng, count, triangles, target):
    """Delaunay mesh with color-edge weighted vertices and shared connectivity.

    Four hull corners and N interior points yield 2N+2 triangles. Sharing the
    mesh across individuals gives corresponding triangles a common meaning.
    """
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'triangle-matplotlib'))
    from matplotlib.tri import Triangulation
    pixels = np.asarray(target, dtype=float) / 255
    interior_count = triangles // 2 - 1
    available = (target.height - 2) * (target.width - 2)
    if interior_count > available or min(target.size) < 4:
        raise ValueError('Adaptive mesh needs a larger target or fewer triangles')
    dy, dx = np.gradient(pixels, axis=(0, 1))
    edge = np.sqrt(np.mean(dx * dx + dy * dy, axis=2))[1:-1, 1:-1].ravel()
    weights = edge ** 2 + 1e-12
    probabilities = .2 / len(weights) + .8 * weights / weights.sum()
    indices = rng.choice(available, interior_count, replace=False, p=probabilities)
    y, x = np.unravel_index(indices, (target.height - 2, target.width - 2))
    scale = np.array([target.width - 1, target.height - 1])
    interior = (np.c_[x + 1, y + 1] + rng.uniform(-.3, .3, (interior_count, 2))) / scale
    points = np.r_[np.array([[0., 0.], [1., 0.], [1., 1.], [0., 1.]]), interior]
    mesh = Triangulation(points[:, 0], points[:, 1]).triangles
    if len(mesh) != triangles:
        raise ValueError('Unexpected mesh size; choose another seed')
    result = []
    for _ in range(count):
        vertices = points.copy()
        vertices[4:] += rng.normal(0, .35, (interior_count, 2)) / scale
        vertices = np.clip(vertices, 0, 1)
        genes = []
        for indices in mesh:
            v = vertices[indices]
            mask = Image.new('L', target.size)
            ImageDraw.Draw(mask).polygon([tuple(p) for p in v * scale], fill=255)
            selected = pixels[np.asarray(mask) > 0]
            color = selected.mean(axis=0) if len(selected) else pixels.mean(axis=(0, 1))
            values = np.clip(np.r_[v.ravel(), color + rng.normal(0, .008, 3), .995], .001, .999)
            genes.append(np.log(values / (1 - values)))
        result.append(genes)
    return np.asarray(result)


def breed(population, scores, rng, sigma=.35):
    order = np.argsort(scores)[::-1]
    parents = population[order[:max(2, len(population) // 2)]]
    children = [population[order[0]].copy()]
    while len(children) < len(population):
        a, b = parents[rng.integers(len(parents), size=2)]
        mask = rng.random((len(a), 1)) < .5
        child = np.where(mask, a, b).copy()
        # Keep expected changed genes roughly constant as triangle counts grow.
        change = rng.random(child.shape) < min(.3, 2 / len(child))
        child += change * rng.normal(0, sigma, child.shape)
        children.append(np.clip(child, -8, 8))
    return np.asarray(children)


def fit_reward(x, y, steps=600, learning_rate=.1, regularization=.02):
    """Bradley–Terry logistic loss on feature differences; ties have y=.5."""
    x, y = np.asarray(x), np.asarray(y)
    scale = np.maximum(np.sqrt((x * x).mean(axis=0)), .05)
    z = x / scale
    weights = np.zeros(x.shape[1])
    losses = []
    for _ in range(steps):
        logits = z @ weights
        p = 1 / (1 + np.exp(-np.clip(logits, -40, 40)))
        gradient = z.T @ (p - y) / len(y) + regularization * weights
        weights -= learning_rate * gradient
        losses.append(float(np.mean(np.logaddexp(0, logits) - y * logits)
                            + regularization * np.sum(weights ** 2) / 2))
    return weights / scale, losses


def policy_step(mean, reference, sigma, actions, rewards, lr=.02, kl_weight=.02):
    """Unbiased leave-one-out baseline for the Gaussian score-function gradient.

    Fixed sigma; analytical KL to initial policy penalizes mean drift. No
    clipping of sampled actions: that would change the policy distribution.
    """
    n = len(rewards)
    if n < 2:
        raise ValueError('REINFORCE requires a batch of at least two actions')
    rewards = np.asarray(rewards)
    advantages = rewards - (rewards.sum() - rewards) / (n - 1)
    gradient = np.mean(advantages[:, None, None] * (actions - mean) / sigma ** 2, axis=0)
    gradient -= kl_weight * (mean - reference) / sigma ** 2
    norm = np.linalg.norm(gradient)
    mean = mean + lr * gradient / max(1., norm)
    return mean


def save_best(directory, genome, target, method, **extra):
    directory = Path(directory)
    directory.mkdir(parents=True, exist_ok=True)
    render(genome, target).save(directory / 'best.png')
    atomic_json(directory / 'best.json', dict(genome=np.asarray(genome).tolist(),
                target_sha256=target_hash(target), method=method,
                triangles=len(genome), mae=1 - quality(genome, target), **extra))


def make_demo(path):
    """Original geometric fixture, not a reproduction of a recommended artwork."""
    image = Image.new('RGB', (128, 96), '#f2e8cf')
    d = ImageDraw.Draw(image)
    d.rectangle((8, 8, 65, 57), fill='#e63946')
    d.polygon([(30, 87), (78, 15), (118, 87)], fill='#245da8')
    d.ellipse((78, 5, 113, 40), fill='#f5bc32')
    image.save(path)
