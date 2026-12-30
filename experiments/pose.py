"""Nearest-view orientation estimation, in radians throughout."""
import argparse
from pathlib import Path
import numpy as np
from scratchml import PCA


def angular_error(pred, target):
    delta = np.asarray(pred) - target
    return np.abs(np.arctan2(np.sin(delta), np.cos(delta)))


def synthetic():
    """Render an asymmetric marker with a small amount of sensor noise."""
    rng = np.random.default_rng(13)

    def render(angles):
        y, x = np.mgrid[-1:1:32j, -1:1:32j]
        cos, sin = np.cos(angles[:, None, None]), np.sin(angles[:, None, None])
        u, v = x * cos + y * sin, y * cos - x * sin
        body = np.exp(-((u / .52)**2 + (v / .16)**2))
        tip = np.exp(-(((u - .55) / .12)**2 + (v / .12)**2))
        return (body + tip + rng.normal(0, .025, body.shape)).reshape(len(angles), -1)

    targets = rng.uniform(0, 2*np.pi, 64)
    return render(np.arange(128)*2*np.pi/128), render(targets), targets


def boat(root):
    from PIL import Image

    def load(path, n):
        rows = []
        for i in range(n):
            with Image.open(path / f"img_{i}.png") as im:
                rows.append(np.asarray(im.convert("L"), dtype=float).ravel() / 255)
        return np.stack(rows)

    return (load(root / "Train/UnProcessed", 128),
            load(root / "Test/Boat32/UnProcessed", 64),
            np.loadtxt(root / "Test/RandAng.txt", delimiter=",").ravel())


def evaluate(train, test, angles, variance=.90):
    if len(angles) != len(test):
        raise ValueError("One angle is required per test image")
    model = PCA(variance).fit(train)
    a, b = model.transform(train), model.transform(test)
    distances = (b**2).sum(1)[:, None] + (a**2).sum(1) - 2*b @ a.T
    pred = distances.argmin(axis=1) * (2*np.pi/len(train))
    err = np.degrees(angular_error(pred, angles))
    return dict(dimensions=a.shape[1], retained=round(float(model.retained_), 5),
                raw_mae=round(float(np.degrees(abs(pred - angles)).mean()), 3),
                circular_mae=round(float(err.mean()), 3),
                p95=round(float(np.percentile(err, 95)), 3),
                wrapped=int((abs(pred - angles) > np.pi).sum()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--boat", type=Path)
    args = parser.parse_args()
    dataset = boat(args.boat) if args.boat else synthetic()
    print(evaluate(*dataset))
