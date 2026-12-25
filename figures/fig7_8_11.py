"""Figs. 7, 8 and 11 from the numbers that wheat/14 prints (results/wheat_figure_numbers.txt).
Usage: python figures/fig7_8_11.py results/wheat_figure_numbers.txt   (figures are saved in the current folder)
"""
import sys, ast, re, datetime as dt, numpy as np, matplotlib; matplotlib.use('Agg')
import matplotlib.pyplot as plt, matplotlib.dates as md; from matplotlib.collections import PolyCollection; from matplotlib.colors import LogNorm
plt.rcParams.update({'font.size': 8, 'axes.titlesize': 9, 'axes.labelsize': 9, 'xtick.labelsize': 8, 'ytick.labelsize': 8, 'legend.fontsize': 8, 'axes.titlelocation': 'left', 'axes.spines.top': False, 'axes.spines.right': False, 'legend.frameon': False, 'pdf.fonttype': 42, 'savefig.bbox': 'tight'})
L = [l.strip() for l in open(sys.argv[1])]; letter = lambda a, s, dx=-.2: a.text(dx, 1.06, s, transform=a.transAxes, fontsize=10, fontweight='bold')
# Fig. 7
NM = [('S', 'MobileNetV3-S', .78, .970), ('L', 'MobileNetV3-L', .70, .976), ('R', 'ResNet-50', .88, .968), ('C', 'ConvNeXt-Tiny', .69, .975), ('F', 'Random forest', 1.42, .935), ('K', 'Colour segmentation', 2.17, .854)]
H = {l.split()[1]: np.array([list(map(int, t.split(','))) for t in l.split()[2:]]) for l in L if l.startswith('@7')}
hexa = np.array([[.5, -1 / 6], [.5, 1 / 6], [0, 1 / 3], [-.5, 1 / 6], [-.5, -1 / 6], [0, -1 / 3]]) * [100 / 45, 100 / 25]   # cells of a 45-column hexbin over 0-100
fig7, ax = plt.subplots(2, 3, figsize=(5.8, 4.0), sharex=True, sharey=True)
for a, (k, n, mae, ccc) in zip(ax.flat, NM):
    h = H[k]; c = PolyCollection([hexa + [x / 10, y / 10] for x, y, _ in h], array=h[:, 2], norm=LogNorm(1, 5600), cmap='viridis', linewidths=.1, edgecolors='face'); a.add_collection(c); a.plot([0, 100], [0, 100], color='#C8553D', lw=.9)
    a.set_xlim(-2, 102); a.set_ylim(-3, 102); a.set_title(n); a.text(99, 3, f'MAE {mae:.2f}\nCCC {ccc:.3f}', ha='right', va='bottom'); a.set_xticks([0, 50, 100]); a.set_yticks([0, 50, 100])
fig7.supxlabel('Reference severity (%)', fontsize=9, y=.0); fig7.supylabel('Predicted severity (%)', fontsize=9, x=.03); fig7.subplots_adjust(hspace=.28, wspace=.12, right=.87); fig7.colorbar(c, cax=fig7.add_axes([.9, .2, .018, .6]), label='Photos per cell'); fig7.savefig('Fig7_scatter.pdf')
# Fig. 8
fig8, ax = plt.subplots(1, 3, figsize=(6.8, 2.3)); ep = np.arange(1, 15); B = ['0–1', '1–5', '5–20', '20–50', '>50']
for col, c, l, ls in (('2', '#3A7CA5', 'training', '-'), ('3', '#C8553D', 'held-out plots', '--')):
    s = next(x for x in L if x.startswith(f'@8 {col} ')); m, lo, hi = (np.array(ast.literal_eval(v)) for v in re.findall(r'\[.*?\]', s)); ax[0].plot(ep, m, color=c, ls=ls, label=l); ax[0].fill_between(ep, lo, hi, color=c, alpha=.2, lw=0)
ax[0].set_yscale('log'); ax[0].set_yticks([.01, .02, .05, .1]); ax[0].set_yticklabels(['0.01', '0.02', '0.05', '0.10']); ax[0].minorticks_off(); ax[0].set_xticks([1, 5, 10, 14]); ax[0].set_xlabel('Epoch'); ax[0].set_ylabel('Smooth-L1 loss'); ax[0].legend(loc='upper right'); ax[0].set_title('Training')
for k, n, c, mk, ls in (('L', 'MobileNetV3-L', '#222222', 'o', '-'), ('F', 'Random forest', '#3A7CA5', 's', '--'), ('K', 'Colour segmentation', '#E0A458', '^', ':')):
    m, b = (ast.literal_eval(v) for v in re.findall(r'\[.*?\]', next(x for x in L if x.startswith(f'@8b {k} ')))); ax[1].plot(B, m, color=c, marker=mk, ls=ls, ms=4, label=n); ax[2].plot(B, b, color=c, marker=mk, ls=ls, ms=4)
ax[1].legend(loc='upper left', handlelength=2.2); ax[1].set_ylim(-1, 40); ax[1].set_ylabel('Absolute error (points)'); ax[1].set_title('Error by severity'); ax[2].axhline(0, color='#999999', lw=.7); ax[2].set_ylabel('Mean error (points)'); ax[2].set_title('Bias by severity')
for a in ax[1:]: a.set_xlabel('Reference severity (%)'); a.margins(x=.06)
[letter(a, s, -.3) for a, s in zip(ax, 'abc')]; fig8.tight_layout(w_pad=.8); fig8.savefig('Fig8_training_error.pdf')
# Fig. 11
fig11, ax = plt.subplots(1, 2, figsize=(6.8, 2.4), sharey=True)
for a, y, s in zip(ax, (2023, 2024), 'ab'):
    T = [np.array([list(map(float, t.split(','))) for t in l.split()[2:]]) for l in L if l.startswith(f'@11 {y}')]; day = lambda v: [dt.date(y, 1, 1) + dt.timedelta(int(d) - 1) for d in v]; D = {}
    for z in T:
        a.plot(day(z[:, 0]), z[:, 1] / 100, color='#8FA9B7', lw=.6, alpha=.8); [D.setdefault(d, []).append(v / 100) for d, v in z]
    k = sorted(d for d in D if len(D[d]) >= 5); a.plot(day(k), [np.mean(D[d]) for d in k], color='#C8553D', lw=2); a.set_title(f'{y} season'); a.xaxis.set_major_locator(md.DayLocator(bymonthday=[1, 10, 20])); a.xaxis.set_major_formatter(md.DateFormatter('%-d %b')); a.margins(x=.03); letter(a, s, -.1); a.set_ylim(-1.5, 79)
ax[0].set_ylabel('Plot severity (%)'); ax[0].plot([], [], color='#8FA9B7', label='one plot'); ax[0].plot([], [], color='#C8553D', lw=2, label='mean of the plots measured that day'); ax[0].legend(loc='upper left'); fig11.tight_layout(); fig11.savefig('Fig11_time_courses.pdf')
