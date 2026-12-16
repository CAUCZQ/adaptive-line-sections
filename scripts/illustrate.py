"""Draw a reproducible 2-D clipping comparison using synthetic observations."""
from pathlib import Path
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, Circle, Rectangle
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from als import ALS


def main():
    x = np.array([[.14, .25], [.27, .40], [.23, .76], [.49, .68],
                  [.60, .82], [.82, .67], [.82, .19], [.61, .26]])
    r = .206
    audit = ALS(x, k=1, rho=r, nodes=127)._audit
    t = (np.arange(512) + .5) / 512
    pts = np.stack(np.meshgrid(t, t), axis=-1)
    labels = np.ones((len(t), len(t)), dtype=int)
    for center in x:
        labels[((pts - center)**2).sum(axis=-1) <= r*r] = 0
    colors = ['#a5e1d7', '#f9d4b2', '#e3e7ee']
    ink = '#183046'
    base = audit.base
    tree = base.z[base._nodes*32:base._start].view('d').reshape(-1, 5)[:, 1:]
    fig, axes = plt.subplots(1, 2, figsize=(8.7, 4.95))
    fig.subplots_adjust(left=.027, right=.973, bottom=.143, top=.905, wspace=.10)
    views = [('Before clipping', tree, base.upper-base.lower),
             ('After clipping', audit.strips.tight, audit.width)]
    for ax, (title, boxes, width) in zip(axes, views):
        mask = labels.copy()
        for x0, y0, x1, y1 in boxes:
            mask[np.ix_((t >= y0) & (t <= y1), (t >= x0) & (t <= x1))] = 2
            ax.add_patch(Rectangle((x0, y0), x1-x0, y1-y0, fc='none', ec='#a4adbb', lw=.45))
        ax.imshow(mask, origin='lower', extent=(0, 1, 0, 1), cmap=ListedColormap(colors),
                  vmin=0, vmax=2, interpolation='nearest')
        for center in x:
            ax.add_patch(Circle(center, r, fc='none', ec=ink, lw=.75, alpha=.65))
        ax.scatter(x[:, 0], x[:, 1], s=26, zorder=4, c=ink, edgecolors='white', linewidths=.8)
        ax.set(xticks=[], yticks=[], xlim=(0, 1), ylim=(0, 1))
        ax.set_title(title, color=ink, fontsize=13, fontweight='bold', loc='left', pad=10)
        ax.set_title(f'{width:.1%} unresolved', color=ink, fontsize=10, loc='right', pad=10)
        for spine in ax.spines.values():
            spine.set_color('#8192a3')
    handles = [Line2D([], [], color=ink, marker='o', lw=0, label='Observation')]
    handles += [Patch(color=c, label=label) for c, label in zip(colors, ['Covered', 'Gap', 'Unresolved'])]
    fig.legend(handles=handles, loc='lower center', bbox_to_anchor=(.5, .02),
               ncol=4, frameon=False, labelcolor=ink)
    fig.savefig(ROOT/'docs'/'clipping.png', dpi=160, facecolor='white')


if __name__ == '__main__':
    main()
