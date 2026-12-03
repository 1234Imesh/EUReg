"""Plot EUReg training curves for CAMUS_same from the training logs.

Reads (no GPU / model needed):
    logs/EUReg/logfile.log   per-iteration lines: "<epoch> TotelIter <it> loss .., DistErr .., Trans: .., Rots: .., Flow: .., Sim: .."
    logs/EUReg/losses.txt    per-validation lines: "<epoch> <DistErr> <NCC> <ParaErr>"  (test set, 400 samples)

If an epoch appears more than once in logfile.log (training was restarted), only the last run of it is kept.

Usage (from CAMUS_same/EUReg):
    python plot_training.py [--log logs/EUReg/logfile.log] [--val logs/EUReg/losses.txt] [--out plots/training/]

Outputs:
    training_curves_per_epoch.csv   per-epoch mean of every training loss term
    01_total_loss.png               total training loss per epoch
    02_loss_terms.png               Trans / Rots / Flow / Sim terms (small multiples)
    03_val_metrics.png              validation DE (mm), I-NCC (%), ParaErr, paper values dashed
    04_train_vs_val_de.png          training-batch DE vs validation DE (mm)
    05_learning_rate.png            poly learning-rate schedule
    00_summary.png                  2x2 overview for a slide
"""
import argparse
import csv
import os
import re
from collections import OrderedDict

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

SPACING = 0.62          # mm per voxel; CornerDistLoss returns voxels
MAX_EPOCH, LR0 = 1000, 1e-4
RESUME = 400           # first run used max_epoch=400; resumed at 400 with max_epoch=1000
PAPER = {'DE': 1.55, 'I-NCC': 93.72}   # Table 2, setting i

C_MAIN, C_SECOND = '#257de0', '#f47230'
C_TEXT, C_MUTED, C_GRID, C_REF = '#191919', '#666666', '#e5e5e5', '#191919'
plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': C_MUTED, 'axes.labelcolor': C_TEXT, 'text.color': C_TEXT,
    'xtick.color': C_MUTED, 'ytick.color': C_MUTED, 'axes.grid': True, 'grid.color': C_GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.spines.top': False,
    'axes.spines.right': False, 'font.size': 10, 'axes.titlesize': 11, 'legend.frameon': False,
    'lines.linewidth': 2,
})

ITER_RE = re.compile(r'^(\d+) TotelIter (\d+) loss (\S+), DistErr (\S+), Trans: (\S+), Rots: (\S+), '
                     r'Flow: (\S+), Sim: (\S+)')
TERMS = ['loss', 'DistErr', 'Trans', 'Rots', 'Flow', 'Sim']


def parse_train(path):
    """Per-epoch mean of each term; a restarted epoch (iteration 1 seen again) replaces the earlier run."""
    runs = OrderedDict()
    with open(path, errors='ignore') as f:
        for line in f:
            m = ITER_RE.match(line)
            if not m:
                continue
            ep, it = int(m.group(1)), int(m.group(2))
            vals = [float(v) for v in m.groups()[2:]]
            if it == 1 or ep not in runs:
                runs[ep] = []
            runs[ep].append(vals)
    epochs = np.array(sorted(runs))
    means = np.array([np.mean(runs[e], axis=0) for e in epochs])
    iters = np.array([len(runs[e]) for e in epochs])
    return epochs, {t: means[:, i] for i, t in enumerate(TERMS)}, iters


def parse_val(path):
    """losses.txt mixes 'Epoch N loss X' tokens with 'N DE NCC ParaErr' records."""
    text = open(path).read()
    text = re.sub(r'Epoch \d+ loss -?[\d.]+', ' ', text)
    rows = [l.split() for l in text.splitlines()]
    rows = [r for r in rows if len(r) == 4]
    a = np.array(rows, dtype=float)
    return a[:, 0].astype(int), a[:, 1] * SPACING, a[:, 2] * 100, a[:, 3]


def smooth(y, k=9):
    if len(y) < k:
        return y
    pad = k // 2
    yp = np.pad(y, pad, mode='edge')
    return np.convolve(yp, np.ones(k) / k, mode='valid')


def save(fig, out, name):
    fig.tight_layout()
    fig.savefig(os.path.join(out, name), dpi=200)
    plt.close(fig)
    print('saved', os.path.join(out, name))


def plot_line(ax, x, y, color=C_MAIN, raw_alpha=0.25, label=None):
    ax.plot(x, y, color=color, lw=1, alpha=raw_alpha)
    ax.plot(x, smooth(y), color=color, lw=2, label=label)


def mark_best(ax, x, y, fmt, lower=True):
    """Dot on the best point; label in the empty corner (upper-right if lower is better, else lower-right)."""
    i = int(np.argmin(y) if lower else np.argmax(y))
    ax.plot(x[i], y[i], 'o', ms=8, color=C_MAIN, mec='white', mew=2, zorder=5)
    ax.text(0.98, 0.95 if lower else 0.05, f'best {fmt.format(y[i])} (epoch {x[i]})', transform=ax.transAxes,
            ha='right', va='top' if lower else 'bottom', fontsize=9, color=C_TEXT)


def paper_line(ax, v, text, below=False):
    ax.axhline(v, color=C_REF, ls='--', lw=1.2)
    ax.annotate(text, (0.01, v), xycoords=('axes fraction', 'data'), xytext=(0, -4 if below else 4),
                textcoords='offset points', va='top' if below else 'bottom', ha='left', fontsize=9, color=C_TEXT)


def mark_resume(ax):
    ax.axvline(RESUME, color=C_MUTED, ls=':', lw=1)
    ax.annotate('resumed,\nLR reset', (RESUME, 1), xycoords=('data', 'axes fraction'), xytext=(4, -4),
                textcoords='offset points', va='top', ha='left', fontsize=8, color=C_MUTED)


def lr_at(e):
    """Repo schedule: 1e-4 (1 - e/1000)^0.9."""
    return LR0 * (1 - e / MAX_EPOCH) ** 0.9


def lr_actual(e):
    """This run: epochs < 400 used max_epoch = 400, then resumed with max_epoch = 1000."""
    e = np.asarray(e, dtype=float)
    return np.where(e < RESUME, LR0 * np.clip(1 - e / RESUME, 0, None) ** 0.9, lr_at(e))


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--log', default='logs/EUReg/logfile.log')
    p.add_argument('--val', default='logs/EUReg/losses.txt')
    p.add_argument('--out', default='plots/training/')
    a = p.parse_args()
    os.makedirs(a.out, exist_ok=True)

    ep, tr, iters = parse_train(a.log)
    vep, vde, vncc, vpar = parse_val(a.val)
    print(f'train epochs {ep[0]}-{ep[-1]} ({len(ep)}), val points {len(vep)} ({vep[0]}-{vep[-1]})')
    short = ep[iters < 600]
    if len(short):
        print('note: epochs with < 600 iterations logged (interrupted):', short.tolist())

    with open(os.path.join(a.out, 'training_curves_per_epoch.csv'), 'w', newline='') as f:
        w = csv.writer(f)
        w.writerow(['epoch', 'iterations'] + TERMS + ['lr'])
        for i, e in enumerate(ep):
            w.writerow([e, iters[i]] + [f'{tr[t][i]:.6f}' for t in TERMS] + [f'{float(lr_actual(e)):.8f}'])

    # 01 total loss
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_line(ax, ep, tr['loss'])
    mark_resume(ax)
    ax.set(title='Total training loss  (Trans + Rots + Flow + Sim)', xlabel='Epoch', ylabel='Loss (mean per epoch)')
    save(fig, a.out, '01_total_loss.png')

    # 02 loss terms, small multiples (different scales -> separate axes, not dual-axis)
    fig, axs = plt.subplots(2, 2, figsize=(9, 6), sharex=True)
    titles = {'Trans': 'Translation SmoothL1', 'Rots': 'Rotation SmoothL1', 'Flow': 'Flow loss',
              'Sim': 'Similarity (−LNCC²)'}
    for ax, t in zip(axs.flat, titles):
        plot_line(ax, ep, tr[t])
        ax.set_title(titles[t])
        mark_resume(ax)
    for ax in axs[1]:
        ax.set_xlabel('Epoch')
    save(fig, a.out, '02_loss_terms.png')

    # 03 validation metrics
    fig, axs = plt.subplots(1, 3, figsize=(13, 4))
    axs[0].plot(vep, vde, color=C_MAIN)
    axs[0].set(title='Validation distance error', xlabel='Epoch', ylabel='DE (mm)')
    paper_line(axs[0], PAPER['DE'], f'paper {PAPER["DE"]} mm', below=True)
    mark_best(axs[0], vep, vde, '{:.2f} mm')
    axs[1].plot(vep, vncc, color=C_MAIN)
    axs[1].set(title='Validation image NCC', xlabel='Epoch', ylabel='I-NCC (%)')
    paper_line(axs[1], PAPER['I-NCC'], f'paper {PAPER["I-NCC"]} %', below=True)
    mark_best(axs[1], vep, vncc, '{:.2f} %', lower=False)
    axs[2].plot(vep, vpar, color=C_MAIN)
    axs[2].set(title='Validation parameter error', xlabel='Epoch', ylabel='ParaErr (SmoothL1 t + r)')
    mark_best(axs[2], vep, vpar, '{:.3f}')
    save(fig, a.out, '03_val_metrics.png')

    # 04 train vs val DE (same unit -> one axis)
    fig, ax = plt.subplots(figsize=(7, 4))
    plot_line(ax, ep, tr['DistErr'] * SPACING, color=C_SECOND, label='Training batches')
    ax.plot(vep, vde, color=C_MAIN, label='Validation (test set)')
    ax.text(ep[-1], smooth(tr['DistErr'] * SPACING)[-1], ' train', color=C_TEXT, va='center', fontsize=9)
    ax.text(vep[-1], vde[-1], ' val', color=C_TEXT, va='center', fontsize=9)
    paper_line(ax, PAPER['DE'], 'paper 1.55 mm', below=True)
    mark_resume(ax)
    ax.set(title='Distance error: training vs validation', xlabel='Epoch', ylabel='DE (mm)')
    ax.legend(loc='center right')
    save(fig, a.out, '04_train_vs_val_de.png')

    # 05 learning rate
    e = np.arange(MAX_EPOCH)
    fig, ax = plt.subplots(figsize=(7, 3.5))
    ax.plot(e, lr_actual(e), color=C_MAIN, label='This run (400-epoch schedule, then resumed)')
    ax.plot(e, lr_at(e), color=C_SECOND, ls='--', label='Repo schedule (1000 epochs)')
    ax.set(title='Learning rate: 1e-4 · (1 − epoch/max_epoch)^0.9', xlabel='Epoch', ylabel='Learning rate')
    ax.legend(loc='upper right')
    save(fig, a.out, '05_learning_rate.png')

    # 00 summary for a slide
    fig, axs = plt.subplots(2, 2, figsize=(11, 7))
    plot_line(axs[0, 0], ep, tr['loss'])
    mark_resume(axs[0, 0]); mark_resume(axs[0, 1])
    axs[0, 0].set(title='Total training loss', xlabel='Epoch', ylabel='Loss')
    plot_line(axs[0, 1], ep, tr['DistErr'] * SPACING, color=C_SECOND, label='Training batches')
    axs[0, 1].plot(vep, vde, color=C_MAIN, label='Validation')
    paper_line(axs[0, 1], PAPER['DE'], 'paper 1.55 mm', below=True)
    axs[0, 1].set(title='Distance error', xlabel='Epoch', ylabel='DE (mm)')
    axs[0, 1].legend(loc='center right')
    axs[1, 0].plot(vep, vncc, color=C_MAIN)
    paper_line(axs[1, 0], PAPER['I-NCC'], 'paper 93.72 %', below=True)
    axs[1, 0].set(title='Validation I-NCC', xlabel='Epoch', ylabel='I-NCC (%)')
    axs[1, 1].plot(vep, vpar, color=C_MAIN)
    mark_best(axs[1, 1], vep, vpar, '{:.3f}')
    axs[1, 1].set(title='Validation parameter error', xlabel='Epoch', ylabel='ParaErr')
    save(fig, a.out, '00_summary.png')


if __name__ == '__main__':
    main()
