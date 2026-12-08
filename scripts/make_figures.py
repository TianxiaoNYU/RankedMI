"""Generate the main and supplementary figures from the compact derived data."""
from pathlib import Path
import argparse
import json
import os
import sys
import tempfile
os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir())/'rankedmi-matplotlib'))
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Rectangle, FancyArrowPatch
from matplotlib.colors import LinearSegmentedColormap, to_rgb
from matplotlib.text import Text
from scipy.cluster.hierarchy import linkage, leaves_list
from scipy.spatial.distance import squareform
sys.path.insert(0, str(Path(__file__).resolve().parent))
from analysis.spatial import w2_squared
from analysis.generalization import concentration
from analysis.composition import composition_match

BASE = Path(__file__).resolve().parents[1]
D = BASE/'data/derived'
F = BASE/'results/figures'
INK = '#263943'; BLUE = '#277C9E'; ORANGE = '#BE6C39'; GREEN = '#498773'; PURPLE = '#8868A5'
LIGHT = '#E4E6E7'
LEVELS = ['class', 'subclass', 'supertype', 'cluster']; COLORS = [BLUE, ORANGE, GREEN, PURPLE]
REGION = {1: '#008787', 2: '#3A85A5', 3: '#AE2F7D', 4: '#C47A00'}
REGION_NAME = {1: 'Olfactory', 2: 'Forebrain', 3: 'Hippocampal', 4: 'Cerebellar'}
VMAX = 0.95
plt.rcParams.update({
    'font.family': 'sans-serif', 'font.sans-serif': ['Arial', 'Helvetica', 'Liberation Sans', 'DejaVu Sans'],
    'font.size': 6.6, 'axes.labelsize': 6.6, 'axes.titlesize': 6.8, 'axes.titleweight': 'normal',
    'axes.spines.top': False, 'axes.spines.right': False, 'axes.linewidth': .55,
    'xtick.labelsize': 6.1, 'ytick.labelsize': 6.1, 'xtick.major.width': .55, 'ytick.major.width': .55,
    'xtick.major.size': 2.2, 'ytick.major.size': 2.2, 'xtick.major.pad': 1.8, 'ytick.major.pad': 1.8,
    'legend.fontsize': 6.1, 'legend.frameon': False, 'savefig.facecolor': 'white',
    'svg.fonttype': 'none', 'pdf.fonttype': 42, 'lines.solid_capstyle': 'butt'})


def save(fig, name, png=False):
    F.mkdir(parents=True, exist_ok=True)
    fig.savefig(F/(name+'.pdf'), metadata={'CreationDate': None, 'ModDate': None})
    fig.savefig(F/(name+'.svg'), metadata={'Date': None})
    if png:
        fig.savefig(F/(name+'.png'), dpi=300)
    plt.close(fig)


def label(fig, x, y, letter):
    fig.text(x, y, letter, fontsize=9, weight='bold', va='top', ha='left')


def step(ax, v, **kw):
    v = np.sort(np.asarray(v, float))[::-1]
    return ax.step(np.arange(len(v)+1)/len(v), np.r_[v, v[-1]], where='post', **kw)


def quantile(v, q):
    v = np.sort(np.asarray(v, float))[::-1]
    return v[np.minimum((q*len(v)).astype(int), len(v)-1)]


def rank_ticks(ax, labels=True):
    ax.set_xticks([0, .5, 1])
    ax.set_xticklabels(['0', '0.5', '1'] if labels else [])


def short(name):
    """Drop the numeric prefix of ABC atlas class names."""
    head, _, tail = name.partition(' ')
    return tail if head.isdigit() else name


def class_values(section):
    v = pd.read_csv(D/'axis/class_values.csv.gz')
    return v[v.section.eq(section)].set_index('population')


def map_section(section):
    arrays = np.load(D/'maps/map_sections.npz')
    xy = arrays[section+'__xy'].astype(float)
    classes = arrays[section+'__classes'].astype(str)
    return xy, arrays[section+'__code'].astype(int), classes


def tissue_axes(ax, xy, scale_bar=True, bar_mm=1.0):
    ax.set_aspect('equal')
    pad = .08
    ax.set_xlim(xy[:, 0].min()-pad, xy[:, 0].max()+pad)
    ax.set_ylim(xy[:, 1].max()+pad, xy[:, 1].min()-pad)
    ax.set_axis_off()
    if scale_bar:
        x1 = xy[:, 0].max(); y1 = xy[:, 1].max()+pad*.4
        ax.plot([x1-bar_mm, x1], [y1, y1], color='black', lw=1.0, solid_capstyle='butt', clip_on=False)


def scatter_cells(ax, xy, colors, size, rng=None, order=None):
    if order is None:
        order = np.arange(len(xy)) if rng is None else rng.permutation(len(xy))
    ax.scatter(xy[order, 0], xy[order, 1], s=size, c=colors[order], linewidths=0, rasterized=True)


def segregation_colors(section, xy, code, classes):
    """RGBA color of each cell from its population's Moran's I; ineligible populations gray."""
    values = class_values(section).loc[classes]
    cell_I = values.I.to_numpy()[code]
    eligible = values.eligible.to_numpy()[code]
    colors = plt.cm.viridis(np.clip(cell_I/VMAX, 0, 1))
    colors[~eligible] = to_rgb('#D9D9D9')+(1,)
    return colors


# ---------------------------------------------------------------- tissue microarrays (Fig. 1e,f; Supplementary Fig. 6)

TMA = D/'tma'
TUMOR, NORMAL = '#B4424F', '#5E7F93'
MAIN = ['2023_xenium_breast_tTMA1', '2023_xenium_lung_tTMA1', '2023_xenium_panhuman_tTMA1', '2024_xenium_breast_tTMA1',
        '2023_cosmx_multitissue_tTMA1', '2024_cosmx_multitissue_tTMA1']
PLATFORM_COLOR = {'Xenium': BLUE, 'CosMx': ORANGE, 'MERSCOPE': GREEN}
TTMA2_NAMES = {'BlC': 'Bladder', 'CRC': 'Colorectal', 'Pancreatic cancer': 'Pancreatic', 'OvC': 'Ovarian',
               'Renal cancer': 'Renal', 'Liver cancer': 'Liver', 'Thyroid cancer': 'Thyroid',
               "Lymphoma (Hodgkin's)": 'Hodgkin lymphoma', "Lymphoma (Non-Hodgkin's)": 'Non-Hodgkin lymphoma',
               'Lymphoma (B-cell; Lymph node)': 'B-cell lymphoma', 'Liposarcoma': 'Liposarcoma',
               'Testicular cancer': 'Testicular', 'BrC (DCIS grade 2)': 'DCIS, grade 2', 'BrC (DCIS grade 3)': 'DCIS, grade 3',
               'BrC (Invasive)': 'Invasive breast', 'Kidney cancer': 'Kidney', 'SCC': 'Squamous cell', 'Mel': 'Melanoma',
               'Prostate cancer': 'Prostate'}


def patient_curves(values, meta, section, depth=20):
    """Patient-averaged ranked profiles of tumor and adjacent normal cores, on GRID, for patients with both."""
    grid = (np.arange(200)+.5)/200
    v = values[(values.section == section) & (values.depth == depth) & (values.kind == 'moran')]
    m = meta[(meta.array == 'tTMA1') & meta.tumor.isin([0, 1]) & meta.patient.notna()].set_index('core')
    q = {c: quantile(g.value.to_numpy(), grid) for c, g in v.groupby('core') if c in m.index}
    m = m.loc[list(q)]
    both = m.groupby('patient').tumor.nunique(); m = m[m.patient.isin(both[both == 2].index)]
    Q = pd.DataFrame([q[c] for c in m.index], index=m.index)
    tumor = Q[m.tumor == 1].groupby(m.patient[m.tumor == 1]).mean()
    normal = Q[m.tumor == 0].groupby(m.patient[m.tumor == 0]).mean().loc[tumor.index]
    return grid, tumor, normal


# ---------------------------------------------------------------- Figure 1

def concept_figure():
    selection = json.loads((D/'maps/map_selection.json').read_text())
    section = selection['matched_pair'][1]          # hippocampal member of the moment-matched pair
    partner = selection['matched_pair'][0]
    xy, code, classes = map_section(section)
    values = class_values(section).loc[classes]
    eligible = values.eligible.to_numpy()
    I = values.I.to_numpy()
    order = [c for c in np.argsort(-np.where(eligible, I, -np.inf)) if eligible[c]]
    K = len(order)
    examples = [order[i] for i in (0, 2, 7, K-2)]   # ranks 1, 3, 8 and K-1
    accents = ['#C2185B', '#E08E0B', '#1B7F8C', '#3E5BA9']
    muted = ['#B9A3CF', '#A6C9B2', '#E0B99E', '#A9C1DA', '#D3C88E', '#C9A9A9', '#9FBDBD', '#D3A9C4',
             '#B8CF8E', '#DDBD84', '#A3B2CF', '#CDA0A0', '#A9CFC2', '#D3B8DD', '#BFC78F', '#DDB194']
    palette = np.tile(to_rgb('#ECECEC')+(1,), (len(classes), 1))
    m = 0
    for c in order:
        if c in examples:
            palette[c] = to_rgb(accents[examples.index(c)])+(1,)
        else:
            palette[c] = to_rgb(muted[m % len(muted)])+(1,); m += 1
    rng = np.random.default_rng(7)
    pair_color = ['#222222', '#8C6BB1']   # first and second section of each pair in b and c
    q = (np.arange(4000)+.5)/4000

    W, H0, R3 = 7.09, 4.40, 2.28     # rows 1-2 are drawn R3 inches above the tissue-microarray row
    H = H0+R3
    fig = plt.figure(figsize=(W, H))

    def box(x, y, w, h, dy=R3):  # axes from inches
        return fig.add_axes([x/W, (y+dy)/H, w/W, h/H])

    def letter(x, y, text, dy=R3):
        fig.text(x/W, (y+dy)/H, text, fontsize=9, weight='bold', va='top', ha='left')

    def profile_axes(ax):
        ax.set(xlim=(0, 1), ylim=(-.03, .95), yticks=[0, .3, .6, .9]); rank_ticks(ax)
        ax.set_xlabel('Fractional population rank', labelpad=1.5)
        ax.set_ylabel("Moran's $I$", labelpad=1.5)

    def pair_profiles(ax, arrays, names, y0, w2_text, w2_y):
        curves = [quantile(vals, q) for vals in arrays]
        ax.fill_between(q, curves[0], curves[1], color='#DDDDDD', lw=0)
        for vals, color, name, y in zip(arrays, pair_color, names, y0):
            step(ax, vals, color=color, lw=1.1)
            ax.text(1.0, y, name, color=color, ha='right', va='top', fontsize=5.6, weight='bold',
                    transform=ax.transAxes)
            ax.text(1.0, y-.08, f'mean {vals.mean():.3f}\nSD {vals.std():.3f}, $K$ = {len(vals)}', color=color,
                    ha='right', va='top', fontsize=5.3, transform=ax.transAxes, linespacing=1.05)
        ax.text(1.0, w2_y, w2_text, ha='right', va='top', fontsize=5.4, transform=ax.transAxes, linespacing=1.05)
        profile_axes(ax)

    # a, construction on one section -------------------------------------------------------------
    r1, r1h = 2.70, 1.30          # bottom and height of the row-1 plots
    letter(0, H0, 'a')
    ax = box(.04, 2.66, 1.34, 1.34)
    scatter_cells(ax, xy, palette[code], .18, rng)
    tissue_axes(ax, xy)
    ax.set_title(f'Cell classes, section {section.replace("Zhuang-ABCA-1.", "")}', pad=2, fontsize=6.3)
    ax.text(1.0, -.02, '1 mm', transform=ax.transAxes, ha='right', va='top', fontsize=5.4)
    ax.text(0, -.02, f'{K} eligible classes\n{len(xy):,} cells', transform=ax.transAxes, ha='left', va='top',
            fontsize=5.4, linespacing=1.05)
    tw, th, tx, ty = .62, .58, 1.62, [3.57, 2.70]
    for i, c in enumerate(examples):
        row, col = divmod(i, 2)
        a = box(tx+col*(tw+.12), ty[row], tw, th)
        focal = code == c
        cols = np.tile(to_rgb('#E3E3E3')+(1,), (len(xy), 1))
        cols[focal] = palette[c]
        scatter_cells(a, xy, cols, .09, order=np.r_[np.flatnonzero(~focal), np.flatnonzero(focal)])
        tissue_axes(a, xy, scale_bar=False)
        a.text(.5, 1.02, short(classes[c]), transform=a.transAxes, ha='center', va='bottom',
               fontsize=5.7, weight='bold', color=accents[i])
        a.text(.5, -.02, f'$I$ = {I[c]:.2f}', transform=a.transAxes, ha='center', va='top', fontsize=5.6)
    fig.text((tx+tw+.06)/W, H/H, "Moran's $I$ of each class", ha='center', va='top', fontsize=6.3)
    p = box(3.64, r1, 1.42, r1h)
    v = I[order]
    p.step(np.arange(K+1)/K, np.r_[v, v[-1]], where='post', color=INK, lw=1.05)
    for i, c in enumerate(examples):
        r = order.index(c)
        p.plot((r+.5)/K, I[c], 'o', ms=3.2, color=accents[i], mec='white', mew=.4, zorder=4)
        dx, dy, ha = [(.07, .0, 'left'), (.07, .07, 'left'), (.06, .12, 'left'), (0, .19, 'right')][i]
        p.annotate(f'{short(classes[c])}, rank {r+1}', xy=((r+.5)/K, I[c]), xytext=((r+.5)/K+dx, I[c]+dy),
                   fontsize=5.3, color=accents[i], ha=ha, va='center',
                   arrowprops=dict(arrowstyle='-', lw=.45, color=accents[i], shrinkA=0, shrinkB=2.0))
    j = 1
    p.annotate('', xy=(j/K, v[j]+.05), xytext=((j+1)/K, v[j]+.05),
               arrowprops=dict(arrowstyle='|-|', lw=.5, color=INK, shrinkA=0, shrinkB=0, mutation_scale=1.5))
    p.text((j+1)/K+.015, v[j]+.05, '1/$K$', ha='left', va='center', fontsize=5.4)
    profile_axes(p)
    p.set_title('Ranked profile, labels set aside', pad=3, fontsize=6.3)
    for x0, x1 in [(1.38, 1.56), (3.08, 3.26)]:
        fig.add_artist(FancyArrowPatch((x0/W, (3.35+R3)/H), (x1/W, (3.35+R3)/H), transform=fig.transFigure,
                                       arrowstyle='-|>', mutation_scale=6.5, lw=.75, color='#7A8A91'))

    # b, sections with equal mean and SD ----------------------------------------------------------
    letter(5.22, H0, 'b')
    b = box(5.60, r1, 1.44, r1h)
    pair = []
    for name in [partner, section]:
        vv = class_values(name); pair.append(vv[vv.eligible].I.to_numpy())
    w2 = np.sqrt(w2_squared(*pair))
    pair_profiles(b, pair, [f'{n.replace("Zhuang-ABCA-1.", "")} ({REGION_NAME[g].lower()})'
                            for n, g in [(partner, 1), (section, 3)]], [.98, .70], f'$W_2$ = {w2:.3f}', .41)
    b.set_title('Equal mean and SD', pad=3, fontsize=6.3)

    # c, six-dataset survey -----------------------------------------------------------------------
    r2 = .40                      # bottom of the row-2 plots
    letter(0, 2.26, 'c')
    T = pd.read_csv(D/'survey/six_dataset_ranks.csv.gz'); S = pd.read_csv(D/'survey/six_dataset_samples.csv.gz')
    cohorts = ['Xenium_liver', 'MERFISH_brain', 'CosMx_bowel', 'CODEX_lymphnode', 'MERFISH_lung', 'Xenium_breast']
    titles = ['Liver, Xenium', 'Brain, MERFISH', 'Bowel, CosMx', 'Lymph node, CODEX', 'Lung, MERFISH',
              'Breast, Xenium']
    qq = (np.arange(300)+.5)/300
    sw, sh, sx, sy = 1.06, .56, .52, [1.38, r2]
    for i, (cohort, title) in enumerate(zip(cohorts, titles)):
        row, col = divmod(i, 3)
        ax = box(sx+col*(sw+.16), sy[row], sw, sh)
        t = T[T.cohort.eq(cohort)]; s = S[S.cohort.eq(cohort)]
        curves, nulls = [], []
        for _, frame in t.groupby('sample'):
            frame = frame.sort_values('rank'); vals = frame.I.to_numpy()
            step(ax, vals, color='#9AA7AD', lw=.45, alpha=.55)
            curves.append(quantile(vals, qq))
            nulls.append(frame.null_median.to_numpy()[np.minimum((qq*len(vals)).astype(int), len(vals)-1)])
        ax.plot(qq, np.median(curves, axis=0), color=INK, lw=1.1)
        ax.plot(qq, np.median(nulls, axis=0), color='#C0612B', lw=.75, ls=(0, (2.2, 1.4)))
        k = str(s.K.min()) if s.K.min() == s.K.max() else f'{s.K.min()}–{s.K.max()}'
        ax.set_title(title, pad=8.4, fontsize=6.0)
        ax.text(.5, 1.035, f'{len(s)} section{"s" if len(s) > 1 else ""}, $K$ = {k}', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=5.3, color='#4A5A61')
        ax.set(xlim=(0, 1), ylim=(-.03, .95), yticks=[0, .4, .8]); rank_ticks(ax, labels=row == 1)
        if col:
            ax.set_yticklabels([])
        if i == 0:
            ax.legend(handles=[Line2D([], [], color='#9AA7AD', lw=.8, label='Sections'),
                               Line2D([], [], color=INK, lw=1.1, label='Median'),
                               Line2D([], [], color='#C0612B', lw=.8, ls=(0, (2.2, 1.4)), label='Permuted')],
                      loc='upper right', fontsize=5.2, handlelength=1.3, labelspacing=.15, borderaxespad=0,
                      bbox_to_anchor=(1.0, 1.0))
    fig.text((sx-.32)/W, (r2+sh+.49+R3)/H, "Moran's $I$", rotation=90, va='center', ha='center', fontsize=6.4)
    fig.text((sx+1.5*sw+.16)/W, (.03+R3)/H, 'Fractional population rank', ha='center', va='bottom', fontsize=6.4)

    # d, the same tumors on RNA and protein platforms ---------------------------------------------
    letter(4.26, 2.26, 'd')
    P = pd.read_csv(D/'external/external_pair_distances.csv.gz')
    tissues = ['COAD', 'HCC', 'OV']; platforms = ['Xenium 5K', 'CosMx 6K', 'Stereo-seq v1.3']
    rna = [t+'_'+pl.replace(' ', '_').replace('.', '_') for t in tissues for pl in platforms]
    codex = [r+'_CODEX' for r in rna]
    pp = P[(P['mode'] == 'common') & (P.k == 10) & (P.method == 'centered')]
    lookup = {frozenset([r.sample_a, r.sample_b]): r.distance for r in pp.itertuples()}
    matrix = np.array([[lookup[frozenset([a, c])] for c in codex] for a in rna])
    side = 1.40
    d = box(5.16, .52, side, side)
    im = d.pcolormesh(np.arange(10)-.5, np.arange(10)-.5, matrix, cmap='Blues_r', vmin=0, vmax=.3, rasterized=False)
    d.set(xlim=(-.5, 8.5), ylim=(8.5, -.5))
    for i in [2.5, 5.5]:
        d.axhline(i, color='white', lw=1.0); d.axvline(i, color='white', lw=1.0)
    for i in range(9):
        d.add_patch(Rectangle((i-.46, i-.46), .92, .92, fill=False, lw=.55, edgecolor='#E39B2D', zorder=3))
    nearest = matrix.argmin(axis=1)
    d.scatter(nearest, np.arange(9), s=8, color='white', edgecolor=INK, lw=.4, zorder=4)
    letters = ['X', 'C', 'S']*3
    d.set_xticks(range(9)); d.set_xticklabels(letters, fontsize=5.6)
    d.set_yticks(range(9)); d.set_yticklabels(letters, fontsize=5.6)
    d.tick_params(length=0, pad=1.2)
    d.xaxis.tick_top()
    for spine in d.spines.values():
        spine.set_visible(False)
    for j, t in enumerate(tissues):
        d.text(-1.25, 3*j+1, t, ha='right', va='center', fontsize=6.0)
        d.text(3*j+1, 9.05, t, ha='center', va='top', fontsize=6.0)
    d.text(-3.75, 4, 'RNA section', rotation=90, ha='center', va='center', fontsize=6.3)
    d.text(4, 9.95, 'Adjacent CODEX section', ha='center', va='top', fontsize=6.3)
    d.set_title('Human tumors, centered profiles', pad=11, fontsize=6.4)
    cax = box(5.16+side+.09, .60, .065, side-.16)
    cbar = fig.colorbar(im, cax=cax, ticks=[0, .1, .2, .3]); cbar.solids.set_rasterized(False)
    cbar.outline.set_linewidth(.4)
    cbar.ax.tick_params(labelsize=5.6, length=1.6, pad=1.4, width=.4)
    cbar.set_label('$W_2$', fontsize=6.2, labelpad=1.5)

    # e, tumor and adjacent normal cores of the same patients on two platforms --------------------
    tS = pd.read_csv(TMA/'sections.csv').set_index('section')
    tR = pd.read_csv(TMA/'results.csv.gz')
    tmeta = pd.read_csv(TMA/'core_metadata.csv', dtype={'core': str})
    tvalues = pd.read_csv(TMA/'core_profiles.csv.gz', dtype={'core': str})
    tn = tR[tR.analysis.eq('tumor_normal') & tR.depth.eq(20)].set_index('section')
    letter(0, R3, 'e', dy=0)
    ey, eh = [1.30, .38], .52
    for i, s in enumerate(MAIN):
        row, col = divmod(i, 3)
        ax = box(sx+col*(sw+.16), ey[row], sw, eh, dy=0)
        grid, tumor, normal = patient_curves(tvalues, tmeta, s)
        for frame, color in [(normal, NORMAL), (tumor, TUMOR)]:
            ax.fill_between(grid, frame.quantile(.25), frame.quantile(.75), color=color, alpha=.18, lw=0)
            ax.plot(grid, frame.mean(), color=color, lw=1.0)
        ax.set(xlim=(0, 1), ylim=(-.03, .62), yticks=[0, .3, .6]); rank_ticks(ax, labels=row == 1)
        if col:
            ax.set_yticklabels([])
        ax.set_title(tS.loc[s, 'label'], pad=8.4, fontsize=6.0)
        ax.text(.5, 1.035, f'{int(tn.loc[s, "groups"])} patients, $P$ = {tn.loc[s, "P"]:.3f}', transform=ax.transAxes,
                ha='center', va='bottom', fontsize=5.3, color='#4A5A61')
        if i == 0:
            ax.legend(handles=[Line2D([], [], color=TUMOR, lw=1.1, label='Tumor'),
                               Line2D([], [], color=NORMAL, lw=1.1, label='Adjacent normal')],
                      loc='upper right', fontsize=5.2, handlelength=1.3, labelspacing=.15, borderaxespad=0,
                      bbox_to_anchor=(1.0, 1.0))
    fig.text((sx-.32)/W, (ey[1]+ey[0]+eh)/2/H, "Moran's $I$", rotation=90, va='center', ha='center', fontsize=6.4)
    fig.text((sx+1.5*sw+.16)/W, .03/H, 'Fractional population rank', ha='center', va='bottom', fontsize=6.4)

    # f, tumor types matched between CosMx and Xenium -------------------------------------------------
    letter(4.26, R3, 'f', dy=0)
    pair = pd.read_csv(TMA/'tissue_distances.csv.gz')
    pair = pair[pair.section.eq('2024_cosmx_multitissue_tTMA2') & pair.section_b.eq('2024_xenium_breast_tTMA2')]
    M = pair.pivot(index='type_a', columns='type_b', values='W2')
    types = M.index.tolist(); M = M.loc[types, types].to_numpy()
    leaf = leaves_list(linkage(squareform((M+M.T)/2, checks=False), 'average'))
    M = M[np.ix_(leaf, leaf)]; names = [TTMA2_NAMES.get(types[i], types[i]) for i in leaf]; n = len(names)
    fy = .42
    f = box(5.16, fy, side, side, dy=0)
    im = f.pcolormesh(np.arange(n+1)-.5, np.arange(n+1)-.5, M, cmap='Blues_r', vmin=0, vmax=.2, rasterized=False)
    f.set(xlim=(-.5, n-.5), ylim=(n-.5, -.5))
    for i in range(n):
        f.add_patch(Rectangle((i-.46, i-.46), .92, .92, fill=False, lw=.5, edgecolor='#E39B2D', zorder=3))
    f.scatter(M.argmin(axis=1), np.arange(n), s=5.5, color='white', edgecolor=INK, lw=.35, zorder=4)
    f.set_yticks(range(n)); f.set_yticklabels(names, fontsize=5.1)
    f.set_xticks([])
    f.tick_params(length=0, pad=1.2)
    for spine in f.spines.values():
        spine.set_visible(False)
    f.set_xlabel('Xenium section (same types, same order)', fontsize=6.3, labelpad=3)
    fig.text(4.36/W, (fy+side/2)/H, 'CosMx section', rotation=90, ha='center', va='center', fontsize=6.3)
    f.set_title('Tumor types on two platforms', pad=4, fontsize=6.4)
    cax = box(5.16+side+.09, fy+.08, .065, side-.16, dy=0)
    cbar = fig.colorbar(im, cax=cax, ticks=[0, .1, .2]); cbar.solids.set_rasterized(False)
    cbar.outline.set_linewidth(.4)
    cbar.ax.tick_params(labelsize=5.6, length=1.6, pad=1.4, width=.4)
    cbar.set_label('$W_2$', fontsize=6.2, labelpad=1.5)
    save(fig, 'Figure_1', png=True)


# ---------------------------------------------------------------- Figure 2

def brain_figure():
    axis = D/'axis'
    sections = pd.read_csv(axis/'ap_regions.csv.gz').sort_values(['z', 'section']).reset_index(drop=True)
    profiles = np.load(axis/'profiles.npz')
    selection = json.loads((D/'maps/map_selection.json').read_text())
    sec2 = pd.read_csv(D/'abca2/abca2_sections.csv.gz')
    record = json.loads((D/'abca2/abca2_record.json').read_text())
    cuts = json.loads((axis/'ap_region_record.json').read_text())['boundary_midpoints_mm']
    W = 7.09; H = 4.75
    fig = plt.figure(figsize=(W, H))

    def box(x, y, w, h):  # axes from inches
        return fig.add_axes([x/W, y/H, w/W, h/H])

    def letter(x, y, text):
        fig.text(x/W, y/H, text, fontsize=9, weight='bold', va='top', ha='left')

    xl, xr = .56, 4.0                          # shared AP axis of b and c (inches)
    lim = (-.3, 13.75)

    # a, the medoid section of each group, every cell colored by the Moran's I of its class
    letter(.02, H-.02, 'a')
    data = {g: (name,)+map_section(name) for g, name in selection['representatives'].items()}
    spans = [(np.ptp(xy[:, 0]), np.ptp(xy[:, 1])) for _, xy, _, _ in data.values()]
    left, right, gap, max_h = .3, 4.38, .12, .72
    scale = min((right-left-gap*(len(data)-1))/sum(w for w, _ in spans), max_h/max(h for _, h in spans))
    extra = (right-left-gap*(len(data)-1)-scale*sum(w for w, _ in spans))/(len(data)-1)
    x0 = left; top = H-.33; tallest = scale*max(h for _, h in spans)
    for j, (g, (name, xy, code, classes)) in enumerate(data.items()):
        region = int(g[1])
        w, h = np.ptp(xy[:, 0])*scale, np.ptp(xy[:, 1])*scale
        ax = box(x0, top-h, w, h)
        colors = segregation_colors(name, xy, code, classes)
        scatter_cells(ax, xy, colors, .08, np.random.default_rng(11))
        ax.set_aspect('equal'); ax.set_axis_off()
        ax.set_xlim(xy[:, 0].min(), xy[:, 0].max()); ax.set_ylim(xy[:, 1].max(), xy[:, 1].min())
        row = sections[sections.section.eq(name)].iloc[0]
        lead_I = class_values(name).loc[row.leading_population, 'I']
        fig.text(x0/W, (H-.07)/H, f'{g} {REGION_NAME[region].lower()}', fontsize=6.2, weight='bold',
                 color=REGION[region], va='top')
        fig.text(x0/W, (H-.195)/H, f'{name[-3:]}, {row.z:.1f} mm', fontsize=5.6, va='top', color='#4A5A61')
        fig.text(x0/W, (top-tallest-.045)/H, f'{short(row.leading_population)}, $I$ = {lead_I:.2f}', fontsize=5.5,
                 va='top')
        if j == len(data)-1:
            xb = xy[:, 0].max(); yb = xy[:, 1].max()
            ax.plot([xb-1, xb], [yb+.12, yb+.12], color='black', lw=.9, clip_on=False)
            ax.text(xb-.5, yb+.2, '1 mm', ha='center', va='top', fontsize=5.3)
        x0 += w+gap+extra

    # b, profiles of all sections at their atlas positions
    b_bottom, b_height = 2.05, 1.0
    letter(.02, b_bottom+b_height+.42, 'b')
    b = box(xl, b_bottom, xr-xl, b_height)
    z = sections.z.to_numpy()
    values, counts = np.unique(z, return_counts=True)
    mids = (values[1:]+values[:-1])/2
    outer = np.r_[values[0]-(values[1]-values[0])/2, mids, values[-1]+(values[-1]-values[-2])/2]
    edges = np.concatenate([np.linspace(outer[k], outer[k+1], c+1)[:-1] for k, c in enumerate(counts)]+[outer[-1:]])
    grid = (np.arange(400)+.5)/400
    image = np.stack([quantile(profiles[s], grid) for s in sections.section])
    b.pcolormesh(edges, np.linspace(0, 1, 401), image.T, cmap='viridis', vmin=0, vmax=VMAX, rasterized=True)
    for cut in cuts:
        b.axvline(cut, color='white', lw=.8)
    b.set(xlim=lim, ylim=(1, 0), yticks=[0, .5, 1], yticklabels=['0', '0.5', '1'], xticks=[0, 2, 4, 6, 8, 10, 12])
    b.tick_params(labelbottom=False)
    b.set_ylabel('Fractional\npopulation rank', labelpad=2, linespacing=1.05)
    for spine in b.spines.values():
        spine.set_visible(False)
    strip = box(xl, b_bottom+b_height+.025, xr-xl, .105)
    bounds = [lim[0]]+list(cuts)+[lim[1]]
    for g in range(1, 5):
        lo_, hi_ = max(bounds[g-1], edges[0]), min(bounds[g], edges[-1])
        strip.add_patch(Rectangle((lo_, 0), hi_-lo_, 1, facecolor=REGION[g], edgecolor='white', lw=.8))
        strip.text((lo_+hi_)/2, .47, f'G{g}', ha='center', va='center', fontsize=5.9, weight='bold', color='white')
    for g, name in selection['representatives'].items():
        strip.plot(float(sections.loc[sections.section.eq(name), 'z'].iloc[0]), 1.42, marker='v', ms=3.3, color=INK,
                   mew=0, clip_on=False)
    strip.set(xlim=lim, ylim=(0, 1)); strip.set_axis_off()
    fig.text(xl/W, (b_bottom+b_height+.25)/H, f'ABCA-1, {len(sections)} coronal sections', ha='left', va='bottom',
             fontsize=6.1, color='#4A5A61')
    cax = box(xr+.08, b_bottom+.1, .06, b_height-.2)
    cb = fig.colorbar(plt.cm.ScalarMappable(norm=plt.Normalize(0, VMAX), cmap='viridis'), cax=cax,
                      ticks=[0, .3, .6, .9])
    cb.outline.set_linewidth(.4); cb.ax.tick_params(labelsize=5.5, length=1.8, pad=1.5, width=.4)
    cb.set_label("Moran's $I$", fontsize=5.9, labelpad=2)

    # c, concentration of segregation along the same axis in two animals
    c_bottom, c_height = .42, 1.2
    letter(.02, c_bottom+c_height+.3, 'c')
    c = box(xl, c_bottom, xr-xl, c_height)
    conc1 = np.array([concentration(profiles[s]) for s in sections.section])
    for cut in cuts:
        c.axvline(cut, color='#C9D0D3', lw=.6, ls=(0, (2, 1.5)), zorder=0)
    c.scatter(sections.z, conc1, s=6.5, c=[REGION[g] for g in sections.AP_region], linewidths=0, zorder=2)
    c.scatter(sec2.z, sec2.concentration, s=8.5, facecolors='none', edgecolors=[REGION[g] for g in sec2.AP_region],
              linewidths=.6, zorder=3)
    c.set(xlim=lim, ylim=(.15, .52), xticks=[0, 2, 4, 6, 8, 10, 12], yticks=[.2, .3, .4, .5])
    c.set_xlabel('Anterior–posterior position (mm)', labelpad=2)
    c.set_ylabel('Concentration\n(top quarter − middle half)', labelpad=2, linespacing=1.05)
    c.legend(handles=[Line2D([], [], ls='', marker='o', ms=3.0, color=INK, mew=0, label=f'ABCA-1 ({len(sections)})'),
                      Line2D([], [], ls='', marker='o', ms=3.2, mfc='none', mec=INK, mew=.6,
                             label=f'ABCA-2 ({len(sec2)})')],
             loc='upper left', fontsize=5.6, handletextpad=.2, borderaxespad=.2, labelspacing=.25, ncol=2,
             columnspacing=1.2, bbox_to_anchor=(0, 1.15))
    c.text(.995, .985, f'$r$ = {record["concentration_pearson"]:.2f}', transform=c.transAxes, ha='right', va='top',
           fontsize=5.8)

    # d, complementary-half retrieval within each annotation level, labelled directly
    rx = 4.9
    letter(4.5, H-.02, 'd')
    d = box(rx, 2.86, 1.58, 1.62)
    table = pd.read_csv(D/'brain/table1_within_resolution_full147.csv.gz')
    observed = table[table.section.eq('Observed')].set_index('method')
    null = pd.read_csv(D/'brain/within_resolution_randomization_summary.csv.gz').set_index(['method', 'level'])
    x = np.arange(4)
    profile_methods = ['profile', 'centered', 'standardized']
    lo = np.min([[null.loc[(mm, l), 'null_q025']*100 for l in LEVELS] for mm in profile_methods], axis=0)
    hi = np.max([[null.loc[(mm, l), 'null_q975']*100 for l in LEVELS] for mm in profile_methods], axis=0)
    d.fill_between(x, lo, hi, color='#CDD4D7', lw=0, zorder=0)
    d.axhline(100/147, color='#5F6E74', lw=.6, ls=(0, (1, 1.4)), zorder=0)
    series = [('profile', 'Full profile', '#0E4D64', '-', 'o', 4.5),
              ('centered', 'Centered', '#1F8A99', '-', 'o', -1.5),
              ('standardized', 'Shape only', '#6DBDBF', '-', 'o', -1.0),
              ('mean_sd', 'Mean + SD', '#C0612B', '-', 's', 2.5),
              ('neighbor_agreement', 'Mixing scores', '#5F6E74', (0, (3, 1.5)), 'D', -1.0),
              ('entropy_deficit', None, '#A3AEB2', (0, (3, 1.5)), 'D', 0)]
    for method, name, color, ls, marker, offset in series:
        y = observed.loc[method, LEVELS].to_numpy(float)
        d.plot(x, y, color=color, lw=1.15, ls=ls, marker=marker, ms=2.8, mec='white', mew=.35)
        if name:
            d.text(3.22, y[-1]+offset, name, color=color, fontsize=5.6, va='center', ha='left', clip_on=False)
    d.text(3.22, (lo[-1]+hi[-1])/2-3.5, 'Permuted', color='#8B979C', fontsize=5.6, va='center', ha='left',
           clip_on=False)
    d.set(xlim=(-.25, 3.15), ylim=(0, 100), xticks=x, yticks=[0, 25, 50, 75, 100])
    ranks = pd.read_csv(D/'brain/brain_ranks.csv.gz', usecols=['sample', 'level', 'K'])
    ranks = ranks[ranks['sample'].str.startswith('ABCA-1.')].drop_duplicates(['sample', 'level'])
    median_k = ranks.groupby('level').K.median()   # median eligible populations per section
    d.set_xticklabels([f'{name} ({median_k[level]:.0f})' for name, level in
                       zip(['Class', 'Subclass', 'Supertype', 'Cluster'], LEVELS)],
                      rotation=35, ha='right', rotation_mode='anchor')
    d.set_ylabel('Correct section (%)', labelpad=2)
    d.set_title('Disjoint halves of each section, ABCA-1', fontsize=6.3, pad=4, loc='left', x=-.06)

    # e, cross-animal matching: each ABCA-2 section placed by its nearest ABCA-1 profile
    letter(4.5, 2.4, 'e')
    e = box(rx, c_bottom, 1.72, 1.72)
    matches = pd.read_csv(D/'abca2/abca2_matches.csv.gz')
    summary = pd.read_csv(D/'abca2/abca2_matching_summary.csv.gz').set_index('method')
    m = matches[matches.method.eq('profile')].merge(sec2[['section', 'AP_region']], on='section')
    e.plot([0, 14], [0, 14], color='#9AA7AD', lw=.6, zorder=0)
    e.scatter(m.z, m.matched_z, s=8.5, facecolors='none', edgecolors=[REGION[g] for g in m.AP_region],
              linewidths=.6, zorder=2)
    e.set(xlim=(-.4, 14), ylim=(-.4, 14), xticks=[0, 4, 8, 12], yticks=[0, 4, 8, 12])
    e.set_xlabel('ABCA-2 position (mm)', labelpad=2)
    e.set_ylabel('Matched ABCA-1\nposition (mm)', labelpad=2, linespacing=1.05)
    e.set_title('Second animal (ABCA-2), nearest ABCA-1 profile', fontsize=6.3, pad=4, loc='left', x=-.06)
    rows = [('Full profile', 'profile'), ('Mean + SD', 'mean_sd'), ('Abundance', 'ranked_abundance')]
    x_name, x_err, x_rho, y0, dy = .40, .83, .99, .19, .057
    e.text(x_err, y0, 'Error', transform=e.transAxes, ha='right', va='bottom', fontsize=5.3, color='#4A5A61')
    e.text(x_rho, y0, '$\\rho$', transform=e.transAxes, ha='right', va='bottom', fontsize=5.3, color='#4A5A61')
    for i, (name, method) in enumerate(rows):
        yy = y0-.012-(i+1)*dy
        weight = 'bold' if method == 'profile' else 'normal'
        e.text(x_name, yy, name, transform=e.transAxes, ha='left', va='bottom', fontsize=5.3, weight=weight)
        e.text(x_err, yy, f'{summary.loc[method, "median_abs_error_mm"]:.2f}', transform=e.transAxes, ha='right',
               va='bottom', fontsize=5.3, weight=weight)
        e.text(x_rho, yy, f'{summary.loc[method, "spearman"]:.2f}', transform=e.transAxes, ha='right',
               va='bottom', fontsize=5.3, weight=weight)
    save(fig, 'Figure_2', png=True)


# ---------------------------------------------------------------- Supplementary figures

def population_palette():
    return np.asarray(plt.get_cmap('tab10').colors)


def random_control_profile(arrays):
    """One fixed-count random-label sample on the displayed synthetic graph."""
    labels = np.random.default_rng(20261029).permutation(arrays['baseline_A'])
    neighbors = arrays['neighbors']; n, k = neighbors.shape
    counts = np.bincount(labels); p = counts/n
    same = np.bincount(labels, weights=(labels[:, None] == labels[neighbors]).sum(axis=1), minlength=len(counts))
    degree = np.bincount(neighbors.ravel(), minlength=n)
    incoming = np.bincount(labels, weights=degree, minlength=len(counts))
    return (same-p*incoming)/(counts*k*(1-p))


def composition_figure():
    """Supplementary Fig. 2: two sections with nearly equal class composition and different profiles."""
    match = composition_match(D)
    (sa, sb), frac = match['pair'], match['fractions']
    names = [x.replace('Zhuang-ABCA-1.', '') for x in (sa, sb)]
    pair_color = ['#222222', '#8C6BB1']
    major = frac[(frac[sa] >= .01) | (frac[sb] >= .01)]
    class_color = dict(zip(major.index, ['#A9C1DA', '#E08E0B', '#C2185B', '#4E9A5B', '#9C755F', '#1B7F8C', '#3E5BA9']))
    regions = pd.read_csv(D/'axis/ap_regions.csv.gz').set_index('section')
    W, H = 7.09, 2.32
    fig = plt.figure(figsize=(W, H))
    top = 1.92                    # top of the plotting area

    def box(x, y, w, h):
        return fig.add_axes([x/W, y/H, w/W, h/H])

    def letter(x, text):
        fig.text(x/W, 1, text, fontsize=9, weight='bold', va='top', ha='left')

    # a, the two sections at one scale
    letter(0, 'a')
    scale, x0 = .45, .05         # inches per millimetre
    for name, s_, color in zip(names, (sa, sb), pair_color):
        xy, code, classes = map_section(s_)
        cols = np.array([to_rgb(class_color.get(c, '#D9D9D9'))+(1,) for c in classes])[code]
        w, h = np.ptp(xy[:, 0])+.16, np.ptp(xy[:, 1])+.16
        ax = box(x0, top-h*scale, w*scale, h*scale)
        scatter_cells(ax, xy, cols, .45, np.random.default_rng(3))
        tissue_axes(ax, xy, scale_bar=s_ == sb, bar_mm=.5)
        ax.set_title(f'{name}, {regions.loc[s_, "z"]:.1f} mm', color=color, weight='bold', fontsize=6.4, pad=3)
        if s_ == sb:
            ax.text(1.0, -.035, '0.5 mm', transform=ax.transAxes, ha='right', va='top', fontsize=5.6)
        x0 += w*scale+.08
    fig.legend(handles=[Line2D([], [], ls='none', marker='o', ms=3.2, color=class_color[n], label=short(n))
                        for n in major.index] +
                       [Line2D([], [], ls='none', marker='o', ms=3.2, color='#D9D9D9', label='Other')],
               loc='lower center', bbox_to_anchor=(1.5/W, .02), ncol=4, fontsize=5.8, handlelength=.7,
               handletextpad=.3, columnspacing=.9, labelspacing=.3)
    # b, class composition
    letter(3.0, 'b')
    ax = box(3.68, .42, .54, 1.50)
    y = np.arange(len(major))
    for k, (s_, color) in enumerate(zip((sa, sb), pair_color)):
        ax.barh(y+(k-.5)*.38, 100*major[s_].to_numpy(), height=.36, color=color, lw=0, label=names[k])
    ax.set_yticks(y); ax.set_yticklabels([short(n) for n in major.index], fontsize=5.9)
    ax.tick_params(axis='y', length=0, pad=1.5)
    ax.set(ylim=(len(major)-.45, -.62), xlim=(0, 60), xticks=[0, 30, 60])
    ax.set_xlabel('Cells (%)', labelpad=1.5)
    ax.legend(loc='lower right', fontsize=5.8, handlelength=.9, handleheight=.65, labelspacing=.25,
              borderaxespad=.1, labelcolor=pair_color)
    ax.set_title(f'Composition, TV = {match["tv"]:.3f}', fontsize=6.4, pad=3, x=.1)
    # c, ranked profiles
    letter(4.33, 'c')
    ax = box(4.66, .42, 1.02, 1.50)
    q = (np.arange(4000)+.5)/4000
    arrays = [frac['I_'+s_].dropna().to_numpy() for s_ in (sa, sb)]
    curves = [quantile(v, q) for v in arrays]
    ax.fill_between(q, curves[0], curves[1], color='#DDDDDD', lw=0)
    for v, color, name, y0 in zip(arrays, pair_color, names, (.98, .72)):
        step(ax, v, color=color, lw=1.15)
        ax.text(1.0, y0, name, color=color, ha='right', va='top', fontsize=6.0, weight='bold', transform=ax.transAxes)
        ax.text(1.0, y0-.08, f'mean {v.mean():.3f}\nSD {v.std():.3f}, $K$ = {len(v)}', color=color, ha='right',
                va='top', fontsize=5.6, transform=ax.transAxes, linespacing=1.05)
    ax.text(1.0, .44, f'$W_2$ = {match["full_W2"]:.3f}', ha='right', va='top', fontsize=5.8, transform=ax.transAxes)
    ax.set(xlim=(0, 1), ylim=(-.03, .75), yticks=[0, .2, .4, .6]); rank_ticks(ax)
    ax.set_xlabel('Fractional population rank', labelpad=1.5)
    ax.set_ylabel("Moran's $I$", labelpad=1.5)
    ax.set_title('Ranked profiles', fontsize=6.4, pad=3)
    # d, composition and profile distances over all section pairs
    letter(5.78, 'd')
    values = pd.read_csv(D/'axis/class_values.csv.gz')
    order = pd.read_csv(D/'axis/ap_regions.csv.gz').sort_values(['z', 'section']).section.tolist()
    counts = values.pivot_table(index='section', columns='population', values='n', fill_value=0).loc[order]
    f = counts.to_numpy(float); f = f/f.sum(axis=1, keepdims=True)
    i, j = np.triu_indices(len(order), 1)
    tv = .5*np.abs(f[i]-f[j]).sum(axis=1)
    full = np.load(D/'axis/full_distances.npy')[i, j]
    ax = box(6.10, .42, .95, 1.50)
    ax.scatter(tv, full, s=.6, color='#9AA7AD', alpha=.35, linewidths=0, rasterized=True)
    ax.axvline(match['tv_threshold'], color='#7A8A91', lw=.6, ls=(0, (2, 1.5)))
    k = np.flatnonzero((np.array(order)[i] == sa) & (np.array(order)[j] == sb))[0]
    ax.plot(tv[k], full[k], 'o', ms=4.2, mfc='white', mec=pair_color[1], mew=1.1, zorder=4)
    ax.annotate(f'{names[0]}–{names[1]}', xy=(tv[k], full[k]), xytext=(.26, full[k]+.065), fontsize=5.8,
                color=pair_color[1], va='center',
                arrowprops=dict(arrowstyle='-', lw=.45, color=pair_color[1], shrinkA=0, shrinkB=2.5))
    ax.text(.98, .03, f'$\\rho$ = {match["spearman_tv_full"]:.2f}', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=5.8)
    ax.set(xlim=(0, 1), ylim=(0, None), xticks=[0, .5, 1])
    ax.set_xticklabels(['0', '0.5', '1'])
    ax.set_xlabel('Composition distance', labelpad=1.5)
    ax.set_ylabel('Full-profile $W_2$', labelpad=1.5)
    ax.set_title(f'All {match["pairs"]:,} pairs', fontsize=6.4, pad=3)
    save(fig, 'Supplementary_Figure_S2')


PERTURBATIONS = [('subsample_0.75', 'Cells 75%'), ('subsample_0.5', 'Cells 50%'), ('subsample_0.25', 'Cells 25%'),
                 ('noise_0.05', 'Label noise 5%'), ('noise_0.1', 'Label noise 10%'), ('noise_0.2', 'Label noise 20%'),
                 ('radius', 'Radius graph'), ('geary', "Geary's $C$")]


def robustness_figure():
    """Supplementary Fig. 4: class-level ABCA-1 profiles under perturbation."""
    R = pd.read_csv(D/'robustness/robustness_replicates.csv.gz')
    cuts = pd.read_csv(D/'robustness/robustness_boundaries.csv.gz')
    record = json.loads((D/'robustness/robustness_record.json').read_text())
    z = pd.read_csv(D/'axis/ap_regions.csv.gz').z
    W, H = 7.09, 4.05
    fig = plt.figure(figsize=(W, H))

    def box(x, y, w, h):
        return fig.add_axes([x/W, y/H, w/W, h/H])

    def letter(x, y, text):
        fig.text(x/W, y/H, text, fontsize=9, weight='bold', va='top', ha='left')

    keys = [k for k, _ in PERTURBATIONS]
    x = np.arange(len(keys))
    group_edges = [-.5, 2.5, 5.5, 6.5, 7.5]

    def categories(ax, ylabel_pad=1.5):
        ax.set_xticks(x); ax.set_xticklabels(['75%', '50%', '25%', '5%', '10%', '20%', 'Radius\ngraph',
                                              "Geary's\n$C$"], fontsize=5.9, linespacing=1.0)
        ax.tick_params(axis='x', length=0, pad=2.5)
        ax.set_xlim(-.6, len(keys)-.4)
        for e in group_edges[1:-1]:
            ax.axvline(e, color='#D5DADC', lw=.6, zorder=0)
        for (a, b), name in zip(zip(group_edges[:-1], group_edges[1:]), ['Cells kept', 'Label noise', '', '']):
            if name:
                ax.text((a+b)/2, -.19, name, transform=ax.get_xaxis_transform(), ha='center', va='top',
                        fontsize=6.0, color='#4A5A61')

    # a, agreement with the unperturbed profiles
    letter(0, H, 'a')
    ax = box(.40, 2.42, 3.00, 1.40)
    for metric, color, marker, off, name in [('distance_spearman_full', INK, 'o', -.14, 'Between-section distances (Spearman $\\rho$)'),
                                             ('concentration_pearson', ORANGE, 'D', .14, 'Concentration (Pearson $r$)')]:
        for i, k in enumerate(keys):
            v = R[R.perturbation.eq(k)][metric].to_numpy()
            ax.scatter(np.full(len(v), i+off), v, s=9, marker=marker, color=color, lw=0, zorder=3,
                       label=name if i == 0 else None)
    ax.set(ylim=(.75, 1.005), yticks=[.8, .9, 1.0])
    ax.set_ylabel('Agreement with\nunperturbed profiles', labelpad=2, linespacing=1.0)
    categories(ax)
    ax.legend(loc='lower right', fontsize=5.8, handletextpad=.3, borderaxespad=.2, labelspacing=.25)
    ax.set_title('Agreement across all 147 sections', fontsize=6.6, pad=4)

    # b, AP groups re-derived after each perturbation
    letter(3.72, H, 'b')
    ax = box(4.62, 2.42, 2.40, 1.40)
    rows, labels, y, centers = [], [], 0, []
    rows.append(('reference', 0)); centers.append((y, 'Unperturbed')); y += 1.9
    for k, name in PERTURBATIONS:
        reps = sorted(cuts[cuts.perturbation.eq(k)].replicate.unique())
        start = y
        for r in reps:
            rows.append((k, r, y)); y += 1
        centers.append(((start+y-1)/2, name)); y += 1.25
    lo, hi = float(z.min()), float(z.max())
    for row in rows:
        k, r = row[0], row[1]
        yy = 0 if k == 'reference' else row[2]
        c = cuts[cuts.perturbation.eq(k) & cuts.replicate.eq(r)].sort_values('boundary').mm.to_numpy()
        edges = np.r_[lo, c, hi]
        for g in range(4):
            ax.add_patch(Rectangle((edges[g], yy-.42), edges[g+1]-edges[g], .84, color=REGION[g+1], lw=0))
    for b_ in record['reference_boundaries_mm']:
        ax.axvline(b_, color='white', lw=.5, ls=(0, (1.5, 1.2)), zorder=3)
    ax.set(xlim=(lo, hi), ylim=(y-.4, -.8), xticks=[0, 2, 4, 6, 8, 10, 12])
    ax.set_yticks([c for c, _ in centers]); ax.set_yticklabels([n for _, n in centers], fontsize=5.9)
    ax.tick_params(axis='y', length=0, pad=2)
    for spine in ['left']:
        ax.spines[spine].set_visible(False)
    ax.set_xlabel('AP position (mm)', labelpad=1.5)
    ax.set_title('Four AP groups, re-segmented', fontsize=6.6, pad=4)

    # c, self-identification
    letter(0, 1.78, 'c')
    ax = box(.40, .44, 3.00, 1.18)
    for metric, color, off, name in [('self_match_full', INK, -.18, 'Full profile'),
                                     ('self_match_standardized', BLUE, .18, 'Standardized profile')]:
        means = [100*R[R.perturbation.eq(k)][metric].mean() for k in keys]
        ax.bar(x+off, means, .34, color=color, lw=0, label=name, zorder=2)
    ax.set(ylim=(0, 100), yticks=[0, 50, 100])
    ax.set_ylabel('Own section\nnearest (%)', labelpad=2, linespacing=1.0)
    categories(ax)
    ax.legend(loc='lower center', ncol=2, fontsize=5.8, handlelength=1.0, columnspacing=1.2, borderaxespad=0,
              bbox_to_anchor=(.5, 1.03))

    # d, label noise contracts every profile
    letter(3.72, 1.78, 'd')
    ax = box(4.62, .44, 1.45, 1.18)
    e = np.linspace(0, .22, 100)
    ax.plot(e, (1-e)**2, color='#9AA7AD', lw=.9, zorder=1, label='$(1-\\varepsilon)^2$')
    for k in ['noise_0.05', 'noise_0.1', 'noise_0.2']:
        f = R[R.perturbation.eq(k)]
        eps = float(k.split('_')[1])
        ax.scatter(np.full(len(f), eps), f.mean_ratio, s=10, color=INK, lw=0, zorder=3)
        ax.scatter(np.full(len(f), eps), f.sd_ratio, s=12, facecolor='none', edgecolor=ORANGE, lw=.6, zorder=3)
    ax.set(xlim=(0, .22), ylim=(.55, 1.02), xticks=[0, .1, .2], yticks=[.6, .8, 1.0])
    ax.set_xticklabels(['0', '0.1', '0.2'])
    ax.set_xlabel('Label noise rate $\\varepsilon$', labelpad=1.5)
    ax.set_ylabel('Ratio to unperturbed', labelpad=1.5)
    ax.legend(handles=[Line2D([], [], color='#9AA7AD', lw=.9, label='$(1-\\varepsilon)^2$'),
                       Line2D([], [], ls='none', marker='o', ms=3, color=INK, label='Mean $I$'),
                       Line2D([], [], ls='none', marker='o', ms=3.2, mfc='none', mec=ORANGE, mew=.6, label='SD of $I$')],
              loc='upper left', fontsize=5.8, handlelength=1.2, borderaxespad=0, labelspacing=.3,
              bbox_to_anchor=(1.04, 1.0))
    ax.set_title('Profile contraction under label noise', fontsize=6.6, pad=4, x=.7)
    save(fig, 'Supplementary_Figure_S4')


def illustration_figure():
    arrays = np.load(BASE/'data/illustration/cloud_100.npz')
    types = pd.read_csv(BASE/'data/illustration/illustration_profiles.csv.gz')
    fig = plt.figure(figsize=(7.12, 3.02))
    red = '#C54743'; teal = '#198C82'; palette = population_palette()
    xy = arrays['coordinates']
    for i, (family, color) in enumerate([('A', red), ('B', teal)]):
        ax = fig.add_axes([.02+i*.325, .22, .292, .688])
        labels = arrays['baseline_'+family]
        for population in range(len(palette)):
            select = labels == population
            ax.scatter(*xy[select].T, s=6.8, c=[palette[population]], linewidths=0, marker='o')
        ax.set(xlim=(0, 1), ylim=(0, 1), aspect='equal')
        ax.set_axis_off()
        ax.set_title(('a   Arrangement A' if family == 'A' else 'b   Arrangement B'), loc='left', fontsize=8, pad=7,
                     weight='bold')
        v = types[types.family.eq(family)].I.to_numpy()
        fig.text(.166+i*.325, .165, f'Mean = {v.mean():.2f}; SD = {v.std():.2f}', ha='center', fontsize=7.1)
    ax = fig.add_axes([.714, .295, .268, .57])
    for family, color in [('A', red), ('B', teal)]:
        v = types[types.family.eq(family)].I.to_numpy()
        step(ax, v, color=color, lw=1.35, label='Arrangement '+family)
        ax.plot((np.arange(len(v))+.5)/len(v), np.sort(v)[::-1], ls='none', marker='o', ms=2.3, color=color)
    step(ax, random_control_profile(arrays), color='#777777', lw=1.2, ls='--', label='Random labels')
    ax.set(xlim=(0, 1), ylim=(-.04, .60), yticks=[0, .2, .4, .6]); rank_ticks(ax)
    ax.set_ylabel("Moran's $I$", labelpad=2)
    ax.set_xlabel('Fractional population rank', labelpad=3)
    ax.set_title('c   Ranked profiles', loc='left', fontsize=8, pad=12, weight='bold')
    ax.legend(loc='upper right', fontsize=6.5, handlelength=1.5)
    fig.text(.327, .10, '1,200 cells per arrangement; same coordinates and population counts', ha='center', fontsize=6.7)
    fig.legend(handles=[Line2D([], [], ls='none', marker='o', ms=3, color=c, label=f'P{i+1}') for i, c in enumerate(palette)],
               loc='center', bbox_to_anchor=(.327, .028), ncol=10, fontsize=5.8, handlelength=.65, columnspacing=.70,
               handletextpad=.25)
    save(fig, 'Supplementary_Figure_S1')


def annotation_figure():
    full = D/'brain'
    T = pd.read_csv(full/'brain_ranks.csv.gz'); C = pd.read_csv(full/'brain_concordance.csv.gz')
    fig = plt.figure(figsize=(3.4, 3.65))
    ax = fig.add_axes([.14, .625, .82, .275])
    sample = 'ABCA-1.081'  # First section in the upper half of the predetermined index list.
    for level, color in zip(LEVELS, COLORS):
        v = T[(T['sample'] == sample) & (T.level == level)].I.to_numpy()
        step(ax, v, color=color, lw=1.25, label=level.title()+f' ({len(v)})')
    ax.set(xlim=(0, 1), ylim=(-.015, .95), yticks=[0, .4, .8]); rank_ticks(ax)
    ax.set_ylabel("Moran's $I$", labelpad=2)
    ax.set_xlabel('Fractional population rank', labelpad=2)
    ax.set_title('a   Four native levels: '+sample, pad=6, loc='left', fontsize=7.6, weight='bold')
    ax.legend(ncol=2, loc='upper right', handlelength=1.15, columnspacing=.9, fontsize=6.3)
    ax = fig.add_axes([.25, .11, .60, .315])
    a = np.ones((4, 4))
    for row in C[(C.k == 10) & (C.threshold == 10) & (C.method == 'profile')].itertuples():
        i = LEVELS.index(row.level_a); j = LEVELS.index(row.level_b); a[i, j] = a[j, i] = row.spearman
    cmap = LinearSegmentedColormap.from_list('light_blues', plt.get_cmap('Blues')(np.linspace(.04, .48, 256)))
    ax.pcolormesh(np.arange(5)-.5, np.arange(5)-.5, a, vmin=0, vmax=1, cmap=cmap, rasterized=False)
    ax.set(xlim=(-.5, 3.5), ylim=(3.5, -.5), aspect='equal')
    for i in range(4):
        for j in range(4):
            ax.text(j, i, f'{a[i, j]:.2f}', ha='center', va='center', fontsize=7.1, color='black')
    ax.set(xticks=range(4), xticklabels=['Class', 'Subcl.', 'Super.', 'Clust.'],
           yticks=range(4), yticklabels=['Class', 'Subclass', 'Supertype', 'Cluster'])
    ax.tick_params(length=0, pad=3, labelsize=6.2)
    fig.text(.10, .495, 'b   Between-section distance concordance', weight='bold', fontsize=7.6)
    fig.text(.10, .462, '147 sections; 10,731 section pairs', fontsize=6.7)
    save(fig, 'Supplementary_Figure_S5')


def external_figure():
    T = pd.read_csv(D/'external/external_types.csv.gz'); B = pd.read_csv(D/'external/external_benchmark.csv.gz')
    fig = plt.figure(figsize=(7.12, 4.1))
    platforms = ['Xenium 5K', 'CosMx 6K', 'Stereo-seq v1.3']; pcolors = [BLUE, ORANGE, GREEN]
    tissues = ['COAD', 'HCC', 'OV']; titles = ['Colon adenocarcinoma', 'Hepatocellular carcinoma', 'Ovarian cancer (confirmation)']
    for i, (tissue, title) in enumerate(zip(tissues, titles)):
        ax = fig.add_axes([.08+i*.31, .64, .255, .27])
        for platform, color in zip(platforms, pcolors):
            for kind, ls, lw in [('transcriptome', '-', 1.15), ('proteome', '--', .95)]:
                f = T[(T.tissue == tissue) & (T.platform == platform) & (T.kind == kind) & (T['mode'] == 'common') & (T.k == 10) & T.eligible]
                step(ax, f.I.to_numpy(), color=color, ls=ls, lw=lw)
        ax.set(xlim=(0, 1), ylim=(-.03, 1.0), yticks=[0, .4, .8]); rank_ticks(ax)
        ax.set_title(title, fontsize=7.2, pad=5)
        ax.set_xlabel('Fractional population rank', fontsize=6.6, labelpad=2)
        if i == 0:
            ax.set_ylabel("Moran's $I$", labelpad=2)
        else:
            ax.set_yticklabels([])
    fig.text(.025, .975, 'a', weight='bold', fontsize=9)
    handles = [Line2D([], [], color=c, lw=1.3, label=p) for p, c in zip(platforms, pcolors)]
    handles += [Line2D([], [], color=INK, lw=1.2, label='RNA'), Line2D([], [], color=INK, lw=1.1, ls='--', label='Adjacent CODEX')]
    fig.legend(handles=handles, loc='center', bbox_to_anchor=(.51, .5), ncol=5, handlelength=1.65, columnspacing=1.6)
    # b, same-tumor retrieval by descriptor
    fig.text(.025, .415, 'b', weight='bold', fontsize=9)
    ax = fig.add_axes([.08, .11, .885, .27])
    methods = ['centered', 'profile', 'standardized', 'mean_sd', 'mean', 'sd', 'ranked_abundance', 'type_count', 'geometry']
    labels = ['Centered\nprofile', 'Full\nprofile', 'Shape\nonly', 'Mean + SD', 'Mean', 'SD', 'Ranked\nabundance',
              'Type\ncount', 'Geometry']
    x = np.arange(len(methods))
    ax.axvspan(-.45, .45, color='#EAF2EF', zorder=0)
    for offset, task, mode, col, name in [(-.17, 'RNA_to_RNA', 'full', BLUE, 'RNA to RNA (18 queries)'),
                                          (.17, 'RNA_to_CODEX', 'common', ORANGE, 'RNA to CODEX (9 queries)')]:
        bf = B[(B.k == 10) & (B.task == task) & (B['mode'] == mode)].set_index('method')
        ax.bar(x+offset, 100*bf.loc[methods, 'tissue_accuracy'].to_numpy(), .32, color=col, label=name, zorder=2)
    ax.axhline(100/3, color='#7C898E', lw=.7, ls=':', zorder=1)
    ax.set(xticks=x, xlim=(-.6, len(methods)-.4), ylim=(0, 100), yticks=[0, 50, 100])
    ax.set_xticklabels(labels, fontsize=6.2, linespacing=1.0)
    ax.get_xticklabels()[0].set_weight('bold')
    ax.tick_params(axis='x', length=0, pad=3)
    ax.set_ylabel('Same tumor (%)', labelpad=2)
    ax.legend(loc='upper right', ncol=2, fontsize=6.2, handlelength=1.2, columnspacing=1.2, borderaxespad=0,
              bbox_to_anchor=(1, 1.13))
    save(fig, 'Supplementary_Figure_S3')


# ---------------------------------------------------------------- Supplementary Fig. 6

def tma_figure():
    """Supplementary Fig. 6: further comparisons on the tissue microarrays (the main ones are Fig. 1e,f)."""
    S = pd.read_csv(TMA/'sections.csv').set_index('section')
    R = pd.read_csv(TMA/'results.csv.gz')
    curves = pd.read_csv(TMA/'tumor_normal_curves.csv.gz')
    meta = pd.read_csv(TMA/'core_metadata.csv', dtype={'core': str})
    cores = pd.read_csv(TMA/'cores.csv.gz', dtype={'core': str})
    W, H = 7.09, 4.30
    fig = plt.figure(figsize=(W, H))

    def box(x, y, w, h):
        return fig.add_axes([x/W, y/H, w/W, h/H])

    def letter(x, y, text):
        fig.text(x/W, y/H, text, fontsize=9, weight='bold', va='top', ha='left')

    seven = MAIN+['2023_merscope_breast_tTMA1']
    shade = {'2023_xenium_breast_tTMA1': '#277C9E', '2023_xenium_lung_tTMA1': '#5FA4C2',
             '2023_xenium_panhuman_tTMA1': '#9BC7DA', '2024_xenium_breast_tTMA1': '#174A5E',
             '2023_cosmx_multitissue_tTMA1': '#D9925C', '2024_cosmx_multitissue_tTMA1': '#9C4F1E',
             '2023_merscope_breast_tTMA1': GREEN}
    top, th = 2.62, 1.22

    # a, where in the profile tumor and normal cores differ
    letter(0, H, 'a')
    ax = box(.50, top, 1.70, th)
    ax.axhline(0, color='#B8C2C6', lw=.6, zorder=0)
    for s in seven:
        f = curves[curves.section.eq(s)]
        ax.plot(f['rank'], f.difference, color=shade[s], lw=.9, ls='-' if s in MAIN else (0, (2.2, 1.4)))
    ax.set(xlim=(0, 1), ylim=(-.045, .115), yticks=[0, .05, .1]); rank_ticks(ax)
    ax.set_xlabel('Fractional population rank', labelpad=1.5)
    ax.set_ylabel('Tumor minus normal $I$', labelpad=1.5)
    ax.set_title('Tumor minus adjacent normal, by rank', fontsize=6.3, pad=4)
    ax.legend(handles=[Line2D([], [], color=BLUE, lw=1.0, label='Xenium (4 sections)'),
                       Line2D([], [], color=ORANGE, lw=1.0, label='CosMx (2)'),
                       Line2D([], [], color=GREEN, lw=1.0, ls=(0, (2.2, 1.4)), label='MERSCOPE (1)')],
              loc='upper right', fontsize=5.3, handlelength=1.6, labelspacing=.2, borderaxespad=.1)

    # b, per-patient differences in two sections on different platforms
    letter(2.48, H, 'b')
    a_s, b_s = '2023_xenium_breast_tTMA1', '2023_cosmx_multitissue_tTMA1'
    ax = box(3.02, top, 1.22, th)

    def deltas(s):
        cc = cores[cores.section.eq(s) & cores.depth.eq(20)].set_index('core')
        m = meta[meta.array.eq('tTMA1') & meta.tumor.isin([0, 1]) & meta.patient.notna()].set_index('core')
        m = m.loc[[c for c in cc.index if c in m.index]]
        both = m.groupby('patient').tumor.nunique(); m = m[m.patient.isin(both[both == 2].index)]
        g = pd.DataFrame(dict(v=cc.loc[m.index, 'mean'], t=m.tumor, p=m.patient)).groupby(['p', 't']).v.mean().unstack()
        return g[1.0]-g[0.0]
    da, db = deltas(a_s), deltas(b_s); shared = da.index.intersection(db.index)
    ax.axhline(0, color='#B8C2C6', lw=.6, zorder=0); ax.axvline(0, color='#B8C2C6', lw=.6, zorder=0)
    ax.scatter(da[shared], db[shared], s=10, color=INK, lw=0, zorder=3)
    lo = min(da[shared].min(), db[shared].min())-.015; hi = max(da[shared].max(), db[shared].max())+.015
    ax.set(xlim=(lo, hi), ylim=(lo, hi), xticks=[-.1, 0, .1], yticks=[-.1, 0, .1])
    ax.set_xlabel(S.loc[a_s, 'label'], labelpad=1.5)
    ax.set_ylabel(S.loc[b_s, 'label'], labelpad=1.5)
    rho = R[R.analysis.eq('patient_difference_agreement') & R.depth.eq(20) & R.depth_b.eq(20)]
    r_ab = rho[((rho.section == a_s) & (rho.section_b == b_s)) | ((rho.section == b_s) & (rho.section_b == a_s))].effect.iloc[0]
    ax.text(.97, .03, f'{len(shared)} patients\n$\\rho$ = {r_ab:.2f}', transform=ax.transAxes, ha='right', va='bottom',
            fontsize=5.4, color='#4A5A61', linespacing=1.1)
    ax.set_title('Per patient, mean $I$', fontsize=6.3, pad=4)

    # c, agreement of per-patient differences between all sections
    letter(4.62, H, 'c')
    k = len(seven)
    Mx = np.full((k, k), np.nan)
    for r in rho.itertuples():
        i, j = seven.index(r.section), seven.index(r.section_b)
        Mx[max(i, j), min(i, j)] = r.effect
    cell = .17
    cx = 6.95-(k-1)*cell
    ax = box(cx, top+th-k*cell, (k-1)*cell, k*cell)
    ax.pcolormesh(np.arange(k)-.5, np.arange(k+1)-.5, np.ma.masked_invalid(Mx[:, :k-1]), cmap='Blues', vmin=0, vmax=1.2)
    for i in range(k):
        for j in range(i):
            v = Mx[i, j]
            ax.text(j, i, f'{v:.2f}'.lstrip('0'), ha='center', va='center', fontsize=4.9,
                    color='white' if v > .6 else INK)
    ax.set(xlim=(-.5, k-1.5), ylim=(k-.5, -.5))
    ax.set_yticks(range(k)); ax.set_yticklabels([f'{S.loc[s, "label"]}  {i+1}' for i, s in enumerate(seven)], fontsize=5.2)
    ax.set_xticks(range(k-1)); ax.set_xticklabels([str(i+1) for i in range(k-1)], fontsize=5.2)
    ax.tick_params(length=0, pad=1.5)
    for spine in ax.spines.values():
        spine.set_visible(False)
    ax.set_title('Agreement between sections, $\\rho$', fontsize=6.3, pad=4)

    # d, share of profile dispersion between groups of cores
    letter(0, 2.02, 'd')
    blocks = [('Patients, tumor cores (tTMA1)', 'patient_identity',
               seven+['2023_merscope_lung_tTMA1', '2024_merscope_breast_tTMA1']),
              ('Normal tissue types (nTMA)', 'tissue_type', ['2023_xenium_breast_nTMA', '2023_xenium_lung_nTMA',
                                                            '2023_xenium_panhuman_nTMA', '2023_cosmx_multitissue_nTMA']),
              ('Tumor types (tTMA2)', 'tissue_type', ['2024_xenium_breast_tTMA2', '2024_cosmx_multitissue_tTMA2'])]
    ax = box(1.45, .30, 1.95, 1.62)
    y, ticks, labels, heads = 0, [], [], []
    for title, analysis, secs in blocks:
        heads.append((y-.15, title)); y += .9
        for s in secs:
            f = R[R.analysis.eq(analysis) & R.section.eq(s)].set_index('depth')
            color = PLATFORM_COLOR[S.loc[s, 'platform']]
            ax.plot([f.effect.min(), f.effect.max()], [y, y], color=color, lw=.7, alpha=.45, solid_capstyle='round')
            ax.plot([f.loc[20, 'chance']]*2, [y-.32, y+.32], color='#8E9A9F', lw=.8)
            ax.scatter(f.loc[20, 'effect'], y, s=12, zorder=3, color=color if f.loc[20, 'P'] < .05 else 'white',
                       edgecolor=color, lw=.6)
            ticks.append(y); labels.append(S.loc[s, 'label']); y += 1
        y += .35
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=5.0)
    ax.tick_params(axis='y', length=0, pad=1.5)
    for yy, t in heads:
        ax.text(-.53, yy, t, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=5.6, color=INK,
                style='italic')
    ax.set(xlim=(.2, .82), ylim=(y-.2, -.6), xticks=[.2, .4, .6, .8])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Share of profile dispersion between groups', labelpad=1.5)
    ax.legend(handles=[Line2D([], [], ls='none', marker='o', ms=3.4, color=INK, label='$P$ < 0.05'),
                       Line2D([], [], ls='none', marker='o', ms=3.4, mfc='white', mec=INK, mew=.6, label='$P$ ≥ 0.05'),
                       Line2D([], [], ls='none', marker='|', ms=5, mew=.8, color='#8E9A9F', label='Permutations')],
              loc='upper right', fontsize=5.3, handletextpad=.2, borderaxespad=.1, labelspacing=.2)

    # e, between-type distances compared between sections
    letter(3.72, 2.02, 'e')
    tm = R[R.analysis.eq('tissue_matching') & R.descriptor.eq('profile') & R.depth.eq(R.depth_b)]
    short_label = lambda s: S.loc[s, 'label'].rsplit(' ', 1)[0]
    blocks = [('Normal tissue types (nTMA)', ['2023_xenium_breast_nTMA', '2023_xenium_lung_nTMA', '2023_xenium_panhuman_nTMA',
                                              '2023_cosmx_multitissue_nTMA']),
              ('Tumor types (tTMA2)', ['2024_xenium_breast_tTMA2', '2024_cosmx_multitissue_tTMA2'])]
    ax = box(5.42, .30, 1.56, 1.62)
    y, ticks, labels, heads = 0, [], [], []
    for title, secs in blocks:
        heads.append((y-.15, title)); y += .9
        for a, b in [(a, b) for i, a in enumerate(secs) for b in secs[i+1:]]:
            f = tm[((tm.section == a) & (tm.section_b == b)) | ((tm.section == b) & (tm.section_b == a))].set_index('depth')
            cross = S.loc[a, 'platform'] != S.loc[b, 'platform']
            color = ORANGE if cross else BLUE
            ax.plot([f.mantel.min(), f.mantel.max()], [y, y], color=color, lw=.7, alpha=.45, solid_capstyle='round')
            ax.scatter(f.loc[20, 'mantel'], y, s=12, zorder=3, color=color if f.loc[20, 'P'] < .05 else 'white',
                       edgecolor=color, lw=.6)
            ticks.append(y); labels.append(f'{short_label(a)} – {short_label(b)}'); y += 1.25
        y += .35
    ax.axvline(0, color='#B8C2C6', lw=.6, zorder=0)
    ax.set_yticks(ticks); ax.set_yticklabels(labels, fontsize=5.0)
    ax.tick_params(axis='y', length=0, pad=1.5)
    for yy, t in heads:
        ax.text(-.98, yy, t, transform=ax.get_yaxis_transform(), ha='left', va='center', fontsize=5.6, color=INK,
                style='italic')
    ax.set(xlim=(-.05, 1.0), ylim=(y-.2, -.6), xticks=[0, .5, 1])
    ax.spines['left'].set_visible(False)
    ax.set_xlabel('Mantel $\\rho$ of between-type distances', labelpad=1.5)
    ax.legend(handles=[Line2D([], [], ls='none', marker='o', ms=3.4, color=BLUE, label='Same platform'),
                       Line2D([], [], ls='none', marker='o', ms=3.4, color=ORANGE, label='Two platforms')],
              loc='center right', bbox_to_anchor=(1.0, .30), fontsize=5.3, handletextpad=.2, borderaxespad=.1,
              labelspacing=.2)
    save(fig, 'Supplementary_Figure_S6')


def main():
    global F
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=F)
    names = ['1', '2', 'S1', 'S2', 'S3', 'S4', 'S5', 'S6']
    parser.add_argument('--figures', nargs='+', choices=names, default=names)
    args = parser.parse_args(); F = args.output
    generators = {'1': concept_figure, '2': brain_figure, 'S1': illustration_figure, 'S2': composition_figure,
                  'S3': external_figure, 'S4': robustness_figure, 'S5': annotation_figure,
                  'S6': tma_figure}
    for name in args.figures:
        generators[name]()
    print('Generated figures: '+', '.join(args.figures)+'.')


if __name__ == '__main__':
    main()
