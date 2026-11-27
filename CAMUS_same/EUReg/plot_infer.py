"""Plot inference results of EUReg on the CAMUS_same test set (paper setting i).

Runs the model once over the test set, computes the paper's metrics per sample for
both the initial pose (T = R = 0, as in infer_raw.py) and EUReg's prediction (as in
infer.py), then writes a CSV, a summary and a set of figures.

Usage (from CAMUS_same/EUReg):
    python plot_infer.py
        -> uses the checkpoint infer.py uses (first file in
           experiments/miccai2025/CAMUS_same/EUReg/)
    python plot_infer.py --ckpt experiments/CAMUS/EUReg/ParaErr1.1666_DistErr2.5203_epoch999.pth.tar

Outputs (default: plots/<checkpoint name>/):
    per_sample_metrics.csv     one row per test sample, all metrics + predicted/true pose
    metrics_summary.txt        mean +- std, next to the paper's Table 2 values
    01_paper_comparison.png    mean of each metric: Initial / EUReg, yours vs paper
    02_metric_distributions.png  per-sample distribution of each metric
    03_de_cdf.png              cumulative distribution of distance error
    04_de_initial_vs_final.png initial DE vs DE after EUReg, per sample
    05_pred_vs_true.png        predicted vs true value for each of the 6 pose parameters
    06_param_errors.png        signed error per pose parameter
    07_qualitative.png         Fig. 3-style images: best / quartiles / worst cases
"""
import argparse
import csv
import glob
import os

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from natsort import natsorted
from pytorch_msssim import SSIM
from torch.utils.data import DataLoader

import losses
from data.datasets import CAMUSDataset
from models import EUReg_FRT_Test

SPACING = 0.62  # mm per voxel (paper Sec. 3)
PARAMS = ['tx', 'ty', 'tz', 'rx', 'ry', 'rz']
METRICS = ['DE', 'I-NCC', 'SSIM', 'TE', 'RE', 'P-NCC']
UNITS = {'DE': 'mm', 'I-NCC': '%', 'SSIM': '%', 'TE': 'mm', 'RE': '°', 'P-NCC': '%'}
LOWER_IS_BETTER = {'DE', 'TE', 'RE'}
# Table 2, setting i
PAPER_EUREG = {'DE': 1.55, 'I-NCC': 93.72, 'SSIM': 75.84, 'TE': 0.79, 'RE': 2.61, 'P-NCC': 96.62}
PAPER_INIT = {'DE': 7.86, 'I-NCC': 54.21, 'SSIM': 34.42, 'TE': 5.25, 'RE': 9.82}

# Colors (categorical slots 1-2 of the reference palette); text/grid in neutral inks
C_EUREG, C_INIT = '#257de0', '#f47230'
C_TEXT, C_MUTED, C_GRID, C_REF = '#191919', '#666666', '#e5e5e5', '#191919'

plt.rcParams.update({
    'figure.facecolor': 'white', 'axes.facecolor': 'white', 'savefig.facecolor': 'white',
    'axes.edgecolor': C_MUTED, 'axes.labelcolor': C_TEXT, 'text.color': C_TEXT,
    'xtick.color': C_MUTED, 'ytick.color': C_MUTED, 'axes.grid': True, 'grid.color': C_GRID,
    'grid.linewidth': 0.8, 'axes.axisbelow': True, 'axes.spines.top': False,
    'axes.spines.right': False, 'font.size': 10, 'axes.titlesize': 11, 'legend.frameon': False,
})


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--ckpt', default=None, help='checkpoint (.pth.tar); default = the one infer.py uses')
    p.add_argument('--test_dir', default='Data/CAMUS_data/Test/')
    p.add_argument('--out', default=None, help='output folder; default plots/<checkpoint name>/')
    p.add_argument('--gpu', type=int, default=0)
    return p.parse_args()


def default_ckpt():
    model_dir = 'experiments/miccai2025/CAMUS_same/EUReg/'
    files = natsorted(os.listdir(model_dir))
    if not files:
        raise SystemExit('No checkpoint in {} - pass --ckpt'.format(model_dir))
    return model_dir + files[0]


def sample_metrics(pred, dof, frame, sampled, corner, sml1, ssim_fn):
    m = {
        'DE': corner(pred, dof).item() * SPACING,
        'TE': torch.norm(pred[:, :3] - dof[:, :3], p=2).item() * SPACING,
        'RE': torch.norm(pred[:, 3:] - dof[:, 3:], p=2).item(),
        'I-NCC': losses.normalized_cross_correlation(frame, sampled).item() * 100,
        'SSIM': ssim_fn(frame, sampled).item() * 100,
        'ParaErr': sml1(pred[:, :3], dof[:, :3]).item() + sml1(pred[:, 3:], dof[:, 3:]).item(),
    }
    m['P-NCC'] = (losses.transformation_parameter_NCC(pred, dof).item() * 100
                  if torch.any(pred != 0) else float('nan'))  # undefined for the all-zero initial pose
    return m


@torch.no_grad()
def run_inference(ckpt, test_dir):
    model = EUReg_FRT_Test((32, 128, 128), dim=12).cuda()
    model.load_state_dict(torch.load(ckpt, map_location='cuda', weights_only=False)['state_dict'])
    model.eval()
    paths = natsorted(glob.glob(os.path.join(test_dir, '*.pkl')))
    if not paths:
        raise SystemExit('No .pkl files in ' + test_dir)
    loader = DataLoader(CAMUSDataset(paths), batch_size=1, shuffle=False, num_workers=4, pin_memory=True)
    corner, sml1 = losses.CornerDistLoss(), nn.SmoothL1Loss()
    ssim_fn = SSIM(data_range=1.0, size_average=True, channel=1)

    rows, imgs = [], {'init': [], 'eureg': [], 'target': []}
    for idx, (vol, frame, dof) in enumerate(loader):
        vol, frame, dof = vol.cuda(), frame.cuda(), dof.cuda()
        pred, sampled = model(vol, frame)
        zero = torch.zeros_like(dof)
        sampled0 = model.transformer(vol, zero).squeeze(2)
        r = {'idx': idx, 'file': os.path.basename(paths[idx])}
        for k, v in sample_metrics(zero, dof, frame, sampled0, corner, sml1, ssim_fn).items():
            r['init_' + k] = v
        for k, v in sample_metrics(pred, dof, frame, sampled, corner, sml1, ssim_fn).items():
            r['eureg_' + k] = v
        for j, p in enumerate(PARAMS):
            r['true_' + p] = dof[0, j].item()
            r['pred_' + p] = pred[0, j].item()
        rows.append(r)
        imgs['init'].append(sampled0.squeeze().cpu().numpy())
        imgs['eureg'].append(sampled.squeeze().cpu().numpy())
        imgs['target'].append(frame.squeeze().cpu().numpy())
        if (idx + 1) % 100 == 0:
            print('  {}/{} samples'.format(idx + 1, len(paths)))
    return rows, {k: np.stack(v) for k, v in imgs.items()}


def col(rows, key):
    return np.array([r[key] for r in rows], dtype=float)


def write_outputs(rows, out, ckpt):
    with open(os.path.join(out, 'per_sample_metrics.csv'), 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    lines = ['Checkpoint: ' + ckpt, 'Test samples: {}'.format(len(rows)), '',
             '{:<7} {:>9} {:>17} {:>9} {:>17}'.format('Metric', 'Init(pap)', 'Init(yours)', 'EUReg(pap)', 'EUReg(yours)')]
    for m in METRICS:
        i, e = col(rows, 'init_' + m), col(rows, 'eureg_' + m)
        init_s = '-' if np.all(np.isnan(i)) else '{:.2f} +- {:.2f}'.format(np.nanmean(i), np.nanstd(i))
        lines.append('{:<7} {:>9} {:>17} {:>9} {:>17}   {}'.format(
            m, PAPER_INIT.get(m, '-'), init_s, PAPER_EUREG[m],
            '{:.2f} +- {:.2f}'.format(np.mean(e), np.std(e)), UNITS[m]))
    de = col(rows, 'eureg_DE')
    lines += ['', 'EUReg DE percentiles (mm): min {:.2f}  25% {:.2f}  median {:.2f}  75% {:.2f}  90% {:.2f}  max {:.2f}'.format(
        *np.percentile(de, [0, 25, 50, 75, 90, 100])),
              'Samples with DE > 3 mm: {} of {}'.format(int((de > 3).sum()), len(de))]
    text = '\n'.join(lines)
    with open(os.path.join(out, 'metrics_summary.txt'), 'w') as f:
        f.write(text + '\n')
    print(text)


def legend_below(ax_or_fig, handles, ncol):
    ax_or_fig.legend(handles=handles, loc='lower center', ncol=ncol, bbox_to_anchor=(0.5, -0.02))


def plot_paper_comparison(rows, out):
    fig, axes = plt.subplots(1, 6, figsize=(16, 3.6))
    labels = ['Initial\npaper', 'Initial\nyours', 'EUReg\npaper', 'EUReg\nyours']
    for ax, m in zip(axes, METRICS):
        init_vals = col(rows, 'init_' + m)
        init_mean = np.nan if np.all(np.isnan(init_vals)) else np.nanmean(init_vals)
        vals = [PAPER_INIT.get(m, np.nan), init_mean, PAPER_EUREG[m], np.mean(col(rows, 'eureg_' + m))]
        top = np.nanmax(vals)
        colors = [C_INIT, C_INIT, C_EUREG, C_EUREG]
        hatches = ['////', '', '////', '']
        for x, (v, c, h) in enumerate(zip(vals, colors, hatches)):
            if np.isnan(v):
                ax.text(x, top * 0.04, 'n/a', ha='center', va='bottom', color=C_MUTED, fontsize=8)
                continue
            ax.bar(x, v, width=0.7, color='white' if h else c, edgecolor=c, hatch=h, linewidth=1.2)
            ax.text(x, v, '{:.2f}'.format(v), ha='center', va='bottom', fontsize=8, color=C_TEXT)
        ax.set_xticks(range(4))
        ax.set_xticklabels(labels, fontsize=8)
        ax.set_title('{} ({}) {}'.format(m, UNITS[m], '↓' if m in LOWER_IS_BETTER else '↑'))
        ax.grid(axis='x', visible=False)
        ax.margins(y=0.15)
    fig.suptitle('Mean metrics: paper Table 2 (hatched) vs this run (solid)', y=1.02)
    fig.tight_layout()
    fig.savefig(os.path.join(out, '01_paper_comparison.png'), dpi=120, bbox_inches='tight')
    plt.close(fig)


def plot_distributions(rows, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 7.5))
    for ax, m in zip(axes.ravel(), METRICS):
        data, colors, names = [], [], []
        i = col(rows, 'init_' + m)
        if not np.all(np.isnan(i)):
            data.append(i[~np.isnan(i)]); colors.append(C_INIT); names.append('Initial')
        data.append(col(rows, 'eureg_' + m)); colors.append(C_EUREG); names.append('EUReg')
        bp = ax.boxplot(data, widths=0.5, patch_artist=True, showfliers=True,
                        medianprops=dict(color=C_TEXT, linewidth=1.5),
                        flierprops=dict(marker='o', markersize=3, alpha=0.5, markeredgewidth=0))
        for patch, c in zip(bp['boxes'], colors):
            patch.set_facecolor(c); patch.set_alpha(0.35); patch.set_edgecolor(c)
        for fl, c in zip(bp['fliers'], colors):
            fl.set_markerfacecolor(c)
        ax.set_xticks(range(1, len(names) + 1))
        ax.set_xticklabels(names)
        pos_e = len(names)
        ax.hlines(PAPER_EUREG[m], pos_e - 0.35, pos_e + 0.35, colors=C_REF, linestyles='--', linewidth=1.5)
        if m in PAPER_INIT and len(names) == 2:
            ax.hlines(PAPER_INIT[m], 0.65, 1.35, colors=C_REF, linestyles='--', linewidth=1.5)
        ax.set_title('{} ({}) {}'.format(m, UNITS[m], '↓' if m in LOWER_IS_BETTER else '↑'))
        ax.grid(axis='x', visible=False)
    handles = [plt.Rectangle((0, 0), 1, 1, fc=C_INIT, alpha=0.35, ec=C_INIT, label='Initial pose'),
               plt.Rectangle((0, 0), 1, 1, fc=C_EUREG, alpha=0.35, ec=C_EUREG, label='EUReg'),
               plt.Line2D([], [], color=C_REF, ls='--', label='Paper mean (Table 2)')]
    fig.suptitle('Per-sample metric distributions ({} test samples)'.format(len(rows)))
    fig.tight_layout(rect=(0, 0.07, 1, 1))
    legend_below(fig, handles, 3)
    fig.savefig(os.path.join(out, '02_metric_distributions.png'), dpi=120)
    plt.close(fig)


def plot_de_cdf(rows, out):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for key, c, name in [('init_DE', C_INIT, 'Initial pose'), ('eureg_DE', C_EUREG, 'EUReg')]:
        d = np.sort(col(rows, key))
        y = np.arange(1, len(d) + 1) / len(d) * 100
        ax.plot(d, y, color=c, linewidth=2, label='{} (median {:.2f} mm)'.format(name, np.median(d)))
    ax.axvline(PAPER_EUREG['DE'], color=C_REF, ls='--', linewidth=1.2, label='Paper EUReg mean ({} mm)'.format(PAPER_EUREG['DE']))
    ax.set_xlabel('Distance error DE (mm)')
    ax.set_ylabel('Test samples with DE ≤ x (%)')
    ax.set_ylim(0, 101)
    ax.set_xlim(left=0)
    ax.set_title('Cumulative distribution of distance error')
    ax.legend(loc='lower right')
    fig.tight_layout()
    fig.savefig(os.path.join(out, '03_de_cdf.png'), dpi=120)
    plt.close(fig)


def plot_de_scatter(rows, out):
    fig, ax = plt.subplots(figsize=(6, 5))
    x, y = col(rows, 'init_DE'), col(rows, 'eureg_DE')
    ax.scatter(x, y, s=22, color=C_EUREG, alpha=0.6, edgecolors='white', linewidths=0.6)
    lim = max(x.max(), y.max()) * 1.05
    ax.plot([0, lim], [0, lim], color=C_MUTED, linewidth=1, ls=':', label='no improvement (y = x)')
    ax.set_xlim(0, lim); ax.set_ylim(0, lim)
    ax.set_aspect('equal')
    ax.set_xlabel('Initial DE (mm)')
    ax.set_ylabel('DE after EUReg (mm)')
    r = np.corrcoef(x, y)[0, 1]
    ax.set_title('Per-sample DE: before vs after (r = {:.2f})'.format(r))
    ax.legend(loc='upper left')
    fig.tight_layout()
    fig.savefig(os.path.join(out, '04_de_initial_vs_final.png'), dpi=120)
    plt.close(fig)


def plot_pred_vs_true(rows, out):
    fig, axes = plt.subplots(2, 3, figsize=(13, 8.5))
    for ax, p in zip(axes.ravel(), PARAMS):
        t, pr = col(rows, 'true_' + p), col(rows, 'pred_' + p)
        unit = 'voxels' if p.startswith('t') else '°'
        lim = max(np.abs(t).max(), np.abs(pr).max()) * 1.08
        ax.plot([-lim, lim], [-lim, lim], color=C_MUTED, ls=':', linewidth=1)
        ax.scatter(t, pr, s=16, color=C_EUREG, alpha=0.55, edgecolors='white', linewidths=0.5)
        ax.set_xlim(-lim, lim); ax.set_ylim(-lim, lim); ax.set_aspect('equal')
        r = np.corrcoef(t, pr)[0, 1]
        mae = np.mean(np.abs(pr - t))
        ax.set_title('{}   r = {:.3f}, MAE = {:.2f} {}'.format(p, r, mae, unit))
        ax.set_xlabel('true ({})'.format(unit))
        ax.set_ylabel('predicted ({})'.format(unit))
    fig.suptitle('Predicted vs true pose parameters (dotted line = perfect prediction)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, '05_pred_vs_true.png'), dpi=120)
    plt.close(fig)


def plot_param_errors(rows, out):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4.2))
    for ax, group, unit, scale in [(axes[0], PARAMS[:3], 'mm', SPACING), (axes[1], PARAMS[3:], '°', 1.0)]:
        data = [(col(rows, 'pred_' + p) - col(rows, 'true_' + p)) * scale for p in group]
        bp = ax.boxplot(data, widths=0.5, patch_artist=True,
                        medianprops=dict(color=C_TEXT, linewidth=1.5),
                        flierprops=dict(marker='o', markersize=3, markerfacecolor=C_EUREG, alpha=0.5, markeredgewidth=0))
        for patch in bp['boxes']:
            patch.set_facecolor(C_EUREG); patch.set_alpha(0.35); patch.set_edgecolor(C_EUREG)
        ax.axhline(0, color=C_MUTED, linewidth=1)
        ax.set_xticks([1, 2, 3])
        ax.set_xticklabels(group)
        ax.set_ylabel('predicted − true ({})'.format(unit))
        ax.set_title('{} error per parameter'.format('Translation' if unit == 'mm' else 'Rotation'))
        ax.grid(axis='x', visible=False)
    fig.tight_layout()
    fig.savefig(os.path.join(out, '06_param_errors.png'), dpi=120)
    plt.close(fig)


def plot_qualitative(rows, imgs, out):
    de = col(rows, 'eureg_DE')
    order = np.argsort(de)
    n = len(order)
    picks = [(order[0], 'best'), (order[n // 4], '25th pct'), (order[n // 2], 'median'),
             (order[3 * n // 4], '75th pct'), (order[-1], 'worst')]
    fig, axes = plt.subplots(len(picks), 5, figsize=(14, 3.0 * len(picks)))
    heads = ['Initial', '|Initial − Target|', 'EUReg', '|EUReg − Target|', 'Target']
    for r_i, (i, name) in enumerate(picks):
        ini, eur, tgt = imgs['init'][i], imgs['eureg'][i], imgs['target'][i]
        panels = [(ini, 'gray'), (np.abs(ini - tgt), 'Reds'), (eur, 'gray'), (np.abs(eur - tgt), 'Reds'), (tgt, 'gray')]
        for c_i, (im, cmap) in enumerate(panels):
            ax = axes[r_i, c_i]
            ax.imshow(im, cmap=cmap, vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([]); ax.grid(False)
            for s in ax.spines.values():
                s.set_visible(False)
            if r_i == 0:
                ax.set_title(heads[c_i])
        axes[r_i, 0].set_ylabel('#{:03d} {}\ninit DE {:.2f} mm'.format(i, name, rows[i]['init_DE']), fontsize=9)
        axes[r_i, 2].set_xlabel('DE {:.2f} mm · NCC {:.1f}%'.format(rows[i]['eureg_DE'], rows[i]['eureg_I-NCC']), fontsize=9)
    fig.suptitle('Qualitative results, ranked by EUReg distance error (difference maps: white = identical)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, '07_qualitative.png'), dpi=110)
    plt.close(fig)


def main():
    args = parse_args()
    torch.cuda.set_device(args.gpu)
    ckpt = args.ckpt or default_ckpt()
    name = os.path.basename(ckpt).replace('.pth.tar', '')
    out = args.out or os.path.join('plots', name)
    os.makedirs(out, exist_ok=True)
    print('Checkpoint:', ckpt)
    print('Output folder:', out)

    rows, imgs = run_inference(ckpt, args.test_dir)
    write_outputs(rows, out, ckpt)
    plot_paper_comparison(rows, out)
    plot_distributions(rows, out)
    plot_de_cdf(rows, out)
    plot_de_scatter(rows, out)
    plot_pred_vs_true(rows, out)
    plot_param_errors(rows, out)
    plot_qualitative(rows, imgs, out)
    print('Saved figures to', out)


if __name__ == '__main__':
    main()
