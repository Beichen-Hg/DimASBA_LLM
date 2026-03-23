"""Paper visualizations for arousal prediction collapse study."""
import json
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from pathlib import Path

plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 13,
    'axes.titlesize': 14,
    'legend.fontsize': 11,
    'figure.dpi': 150,
})

# Calibration coefficients: run_key -> (A_intercept, A_slope)
# cal = intercept + slope * raw  =>  raw = (cal - intercept) / slope
CALIB_A = {
    'd15g':              (2.6706, 0.4966),
    'd18d':              (2.6104, 0.5072),
    'd18i_jpn_base':     (-1.1706, 1.1615),
    'd18j_jpn_ord':      (-1.2210, 1.1643),
    'd18g_eng_rest_base': (1.4996, 0.7149),
    'd18h_eng_rest_ord':  (1.2638, 0.7561),
    'd18k_eng_env_base':  (4.3282, 0.3021),
    'd18l_eng_env_ord':   (3.3643, 0.4362),
}


def invert_calib_a(path, calib_key):
    """Load calibrated A from predictions, invert to get raw A."""
    intercept, slope = CALIB_A[calib_key]
    cal_a = load_va(path)[1]
    raw_a = (cal_a - intercept) / slope
    return raw_a, cal_a

OUT_DIR = Path('reports/figures')
OUT_DIR.mkdir(parents=True, exist_ok=True)


def load_va(path):
    vs, as_ = [], []
    for line in open(path):
        rec = json.loads(line)
        for av in rec.get('Aspect_VA', []):
            v, a = av['VA'].split('#')
            vs.append(float(v))
            as_.append(float(a))
    return np.array(vs), np.array(as_)


def load_paired_va(gold_path, pred_path):
    """Load gold and pred VA aligned by ID+Aspect."""
    gold_map = {}
    for line in open(gold_path):
        rec = json.loads(line)
        for av in rec.get('Aspect_VA', []):
            key = (rec['ID'], av['Aspect'])
            v, a = av['VA'].split('#')
            gold_map[key] = (float(v), float(a))

    gv, ga, pv, pa = [], [], [], []
    for line in open(pred_path):
        rec = json.loads(line)
        for av in rec.get('Aspect_VA', []):
            key = (rec['ID'], av['Aspect'])
            if key in gold_map:
                v, a = av['VA'].split('#')
                gv.append(gold_map[key][0])
                ga.append(gold_map[key][1])
                pv.append(float(v))
                pa.append(float(a))
    return np.array(gv), np.array(ga), np.array(pv), np.array(pa)


# ============================================================
# Figure 1: Arousal distribution histogram (gold vs baseline vs ordrank)
# ============================================================
def fig1_arousal_distribution():
    gold_test = 'data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl'
    pred_base = 'outputs/runs/20260227_165827_d15g_zho3_jpn2/predictions_test.jsonl'
    pred_ord = 'outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_test.jsonl'

    _, gold_a = load_va(gold_test)
    _, base_a = load_va(pred_base)
    _, ord_a = load_va(pred_ord)

    fig, ax = plt.subplots(1, 1, figsize=(7, 4))
    bins = np.linspace(3.5, 7.5, 35)

    ax.hist(gold_a, bins=bins, alpha=0.35, color='#2ca02c', label=f'Gold (σ={gold_a.std():.3f})', density=True)
    ax.hist(base_a, bins=bins, alpha=0.5, color='#1f77b4', label=f'Baseline (σ={base_a.std():.3f})', density=True, histtype='step', linewidth=2)
    ax.hist(ord_a, bins=bins, alpha=0.5, color='#d62728', label=f'+OrdRank (σ={ord_a.std():.3f})', density=True, histtype='step', linewidth=2)

    ax.set_xlabel('Arousal Score')
    ax.set_ylabel('Density')
    ax.set_title('ZHO env: Arousal Prediction Distribution')
    ax.legend()
    ax.set_xlim(3.5, 7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig1_arousal_distribution.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig1_arousal_distribution.pdf', bbox_inches='tight')
    print(f"Fig1 saved. Gold σ={gold_a.std():.3f}, Base σ={base_a.std():.3f}, OrdRank σ={ord_a.std():.3f}")
    plt.close(fig)


# ============================================================
# Figure 2: V vs A collapse comparison (scatter: gold vs pred)
# ============================================================
def fig2_va_scatter():
    gold_test = 'data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl'
    pred_base = 'outputs/runs/20260227_165827_d15g_zho3_jpn2/predictions_test.jsonl'
    pred_ord = 'outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_test.jsonl'

    gv_b, ga_b, pv_b, pa_b = load_paired_va(gold_test, pred_base)
    gv_o, ga_o, pv_o, pa_o = load_paired_va(gold_test, pred_ord)

    fig, axes = plt.subplots(2, 2, figsize=(10, 9))

    for ax, gx, px, dim, title in [
        (axes[0, 0], gv_b, pv_b, 'V', 'Valence — Baseline'),
        (axes[0, 1], ga_b, pa_b, 'A', 'Arousal — Baseline'),
        (axes[1, 0], gv_o, pv_o, 'V', 'Valence — +OrdRank'),
        (axes[1, 1], ga_o, pa_o, 'A', 'Arousal — +OrdRank'),
    ]:
        ax.scatter(gx, px, alpha=0.15, s=8, c='#1f77b4')
        lo, hi = min(gx.min(), px.min()) - 0.3, max(gx.max(), px.max()) + 0.3
        ax.plot([lo, hi], [lo, hi], 'k--', alpha=0.4, linewidth=1)
        ax.set_xlabel(f'Gold {dim}')
        ax.set_ylabel(f'Predicted {dim}')
        ax.set_title(title)
        ratio = px.std() / gx.std() * 100
        rmse = np.sqrt(np.mean((gx - px) ** 2))
        ax.text(0.05, 0.92, f'σ_pred/σ_gold={ratio:.0f}%\nRMSE={rmse:.3f}',
                transform=ax.transAxes, fontsize=10, verticalalignment='top',
                bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig2_va_scatter.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig2_va_scatter.pdf', bbox_inches='tight')
    print("Fig2 saved.")
    plt.close(fig)


# ============================================================
# Figure 3: Cross-domain σ_pred/σ_gold bar chart
# ============================================================
def fig3_cross_domain_sigma():
    datasets = [
        ('ZHO env\n(σ=0.48)',
         'data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl',
         'outputs/runs/20260227_165827_d15g_zho3_jpn2/predictions_test.jsonl',
         'outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_test.jsonl'),
        ('JPN hotel\n(σ=0.56)',
         'data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_test_task1.jsonl',
         'outputs/runs/20260228_111438_d18i_jpn_hotel_baseline/predictions_test.jsonl',
         'outputs/runs/20260228_111447_d18j_jpn_hotel_ordrank/predictions_test.jsonl'),
        ('ENG rest\n(σ=1.13)',
         'data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl',
         'outputs/runs/20260228_111425_d18g_eng_rest_baseline/predictions_test.jsonl',
         'outputs/runs/20260228_111432_d18h_eng_rest_ordrank/predictions_test.jsonl'),
        ('ENG env\n(σ=1.39)',
         'data/DimABSA2026/task-dataset/track_b/subtask_1/eng/eng_environmental_protection_test_task1.jsonl',
         'outputs/runs/20260228_111455_d18k_eng_env_baseline/predictions_test.jsonl',
         'outputs/runs/20260228_111501_d18l_eng_env_ordrank/predictions_test.jsonl'),
    ]

    names, base_ratios, ord_ratios = [], [], []
    for name, gold_path, base_path, ord_path in datasets:
        _, ga = load_va(gold_path)
        _, ba = load_va(base_path)
        _, oa = load_va(ord_path)
        names.append(name)
        base_ratios.append(ba.std() / ga.std() * 100)
        ord_ratios.append(oa.std() / ga.std() * 100)

    x = np.arange(len(names))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    bars1 = ax.bar(x - w/2, base_ratios, w, label='Baseline', color='#1f77b4', alpha=0.8)
    bars2 = ax.bar(x + w/2, ord_ratios, w, label='+OrdRank', color='#d62728', alpha=0.8)
    ax.axhline(100, color='gray', linestyle='--', linewidth=1, alpha=0.6)
    ax.set_ylabel('σ_pred / σ_gold (%)')
    ax.set_title('Arousal Prediction Spread Ratio Across Datasets')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend()
    ax.set_ylim(0, 120)

    for bar in bars1:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.0f}%', ha='center', va='bottom', fontsize=9)
    for bar in bars2:
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 1,
                f'{bar.get_height():.0f}%', ha='center', va='bottom', fontsize=9)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig3_cross_domain_sigma.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig3_cross_domain_sigma.pdf', bbox_inches='tight')
    print("Fig3 saved.")
    plt.close(fig)


# ============================================================
# Figure 4: Per-arousal-region RMSE (baseline vs ordrank)
# ============================================================
def fig4_per_region_error():
    gold_test = 'data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl'
    pred_base = 'outputs/runs/20260227_165827_d15g_zho3_jpn2/predictions_test.jsonl'
    pred_ord = 'outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_test.jsonl'

    _, ga_b, _, pa_b = load_paired_va(gold_test, pred_base)
    _, ga_o, _, pa_o = load_paired_va(gold_test, pred_ord)

    # Define arousal regions
    boundaries = [0, 4.8, 5.2, 5.5, 6.0, 10]
    labels = ['<4.8', '4.8-5.2', '5.2-5.5', '5.5-6.0', '>6.0']

    base_rmse, ord_rmse, counts = [], [], []
    for i in range(len(labels)):
        lo, hi = boundaries[i], boundaries[i+1]
        mask = (ga_b >= lo) & (ga_b < hi)
        if mask.sum() > 0:
            base_rmse.append(np.sqrt(np.mean((ga_b[mask] - pa_b[mask])**2)))
            ord_rmse.append(np.sqrt(np.mean((ga_o[mask] - pa_o[mask])**2)))
            counts.append(mask.sum())
        else:
            base_rmse.append(0)
            ord_rmse.append(0)
            counts.append(0)

    x = np.arange(len(labels))
    w = 0.35
    fig, ax = plt.subplots(figsize=(8, 4.5))
    ax.bar(x - w/2, base_rmse, w, label='Baseline', color='#1f77b4', alpha=0.8)
    ax.bar(x + w/2, ord_rmse, w, label='+OrdRank', color='#d62728', alpha=0.8)

    ax.set_xlabel('Arousal Region')
    ax.set_ylabel('RMSE (Arousal)')
    ax.set_title('ZHO env: Per-Region Arousal RMSE')
    ax.set_xticks(x)
    ax.set_xticklabels([f'{l}\n(n={c})' for l, c in zip(labels, counts)])
    ax.legend()

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig4_per_region_error.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig4_per_region_error.pdf', bbox_inches='tight')
    print("Fig4 saved.")
    plt.close(fig)


# ============================================================
# Figure 5: Ablation bar chart
# ============================================================
def fig5_ablation():
    configs = {
        'Baseline\n(D15g)': [0.5539, 0.5541, 0.5609],
        'Ordinal\nonly': [0.5577, 0.5511, 0.5603],
        'Ranking\nonly': [0.5557, 0.5503, 0.5594],
        'Ordinal+\nRanking': [0.5583, 0.5452, 0.5471],
    }

    names = list(configs.keys())
    means = [np.mean(v) for v in configs.values()]
    stds = [np.std(v) for v in configs.values()]

    colors = ['#1f77b4', '#ff7f0e', '#2ca02c', '#d62728']
    fig, ax = plt.subplots(figsize=(7, 4.5))
    bars = ax.bar(names, means, yerr=stds, capsize=5,
                  color=colors, alpha=0.8, edgecolor='black', linewidth=0.5)

    ax.set_ylabel('test RMSE_VA')
    ax.set_title('Component Ablation (ZHO env, 3-seed)')
    ax.set_ylim(0.540, 0.565)

    for bar, m, s in zip(bars, means, stds):
        ax.text(bar.get_x() + bar.get_width()/2, bar.get_height() + s + 0.0005,
                f'{m:.4f}', ha='center', va='bottom', fontsize=10)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig5_ablation.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig5_ablation.pdf', bbox_inches='tight')
    print("Fig5 saved.")
    plt.close(fig)


# ============================================================
# Figure 1b: Raw vs Calibrated arousal distribution (ZHO env)
# ============================================================
def fig1b_raw_vs_calibrated():
    gold_test = 'data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl'
    pred_base = 'outputs/runs/20260227_165827_d15g_zho3_jpn2/predictions_test.jsonl'
    pred_ord = 'outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_test.jsonl'

    _, gold_a = load_va(gold_test)
    base_raw, base_cal = invert_calib_a(pred_base, 'd15g')
    ord_raw, ord_cal = invert_calib_a(pred_ord, 'd18d')

    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    bins = np.linspace(3.5, 7.5, 35)

    # Left: Raw (pre-calibration)
    ax = axes[0]
    ax.hist(gold_a, bins=bins, alpha=0.35, color='#2ca02c',
            label=f'Gold (σ={gold_a.std():.3f})', density=True)
    ax.hist(base_raw, bins=bins, alpha=0.5, color='#1f77b4',
            label=f'Baseline raw (σ={base_raw.std():.3f})', density=True,
            histtype='step', linewidth=2)
    ax.hist(ord_raw, bins=bins, alpha=0.5, color='#d62728',
            label=f'+OrdRank raw (σ={ord_raw.std():.3f})', density=True,
            histtype='step', linewidth=2)
    ax.set_xlabel('Arousal Score')
    ax.set_ylabel('Density')
    ax.set_title('Pre-Calibration (Raw)')
    ax.legend(fontsize=9)
    ax.set_xlim(3.5, 7.5)

    # Right: Calibrated (post-calibration)
    ax = axes[1]
    ax.hist(gold_a, bins=bins, alpha=0.35, color='#2ca02c',
            label=f'Gold (σ={gold_a.std():.3f})', density=True)
    ax.hist(base_cal, bins=bins, alpha=0.5, color='#1f77b4',
            label=f'Baseline cal (σ={base_cal.std():.3f})', density=True,
            histtype='step', linewidth=2)
    ax.hist(ord_cal, bins=bins, alpha=0.5, color='#d62728',
            label=f'+OrdRank cal (σ={ord_cal.std():.3f})', density=True,
            histtype='step', linewidth=2)
    ax.set_xlabel('Arousal Score')
    ax.set_title('Post-Calibration')
    ax.legend(fontsize=9)
    ax.set_xlim(3.5, 7.5)

    fig.suptitle('ZHO env: Arousal Distribution — Raw vs Calibrated', fontsize=14, y=1.02)
    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig1b_raw_vs_calibrated.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig1b_raw_vs_calibrated.pdf', bbox_inches='tight')
    print(f"Fig1b saved. Base raw σ={base_raw.std():.3f}, cal σ={base_cal.std():.3f}; "
          f"Ord raw σ={ord_raw.std():.3f}, cal σ={ord_cal.std():.3f}")
    plt.close(fig)


# ============================================================
# Figure 3b: Cross-domain σ_pred/σ_gold — raw vs calibrated
# ============================================================
def fig3b_raw_vs_cal_sigma():
    datasets = [
        ('ZHO env',
         'data/DimABSA2026/task-dataset/track_b/subtask_1/zho/zho_environmental_protection_test_task1.jsonl',
         'outputs/runs/20260227_165827_d15g_zho3_jpn2/predictions_test.jsonl', 'd15g',
         'outputs/runs/20260228_075507_d18d_arousal_amplify/predictions_test.jsonl', 'd18d'),
        ('JPN hotel',
         'data/DimABSA2026/task-dataset/track_a/subtask_1/jpn/jpn_hotel_test_task1.jsonl',
         'outputs/runs/20260228_111438_d18i_jpn_hotel_baseline/predictions_test.jsonl', 'd18i_jpn_base',
         'outputs/runs/20260228_111447_d18j_jpn_hotel_ordrank/predictions_test.jsonl', 'd18j_jpn_ord'),
        ('ENG rest',
         'data/DimABSA2026/task-dataset/track_a/subtask_1/eng/eng_restaurant_test_task1.jsonl',
         'outputs/runs/20260228_111425_d18g_eng_rest_baseline/predictions_test.jsonl', 'd18g_eng_rest_base',
         'outputs/runs/20260228_111432_d18h_eng_rest_ordrank/predictions_test.jsonl', 'd18h_eng_rest_ord'),
        ('ENG env',
         'data/DimABSA2026/task-dataset/track_b/subtask_1/eng/eng_environmental_protection_test_task1.jsonl',
         'outputs/runs/20260228_111455_d18k_eng_env_baseline/predictions_test.jsonl', 'd18k_eng_env_base',
         'outputs/runs/20260228_111501_d18l_eng_env_ordrank/predictions_test.jsonl', 'd18l_eng_env_ord'),
    ]

    names = []
    base_raw_r, base_cal_r, ord_raw_r, ord_cal_r = [], [], [], []

    for name, gold_path, base_path, base_ck, ord_path, ord_ck in datasets:
        _, gold_a = load_va(gold_path)
        g_std = gold_a.std()
        br, bc = invert_calib_a(base_path, base_ck)
        orr, oc = invert_calib_a(ord_path, ord_ck)
        names.append(name)
        base_raw_r.append(br.std() / g_std * 100)
        base_cal_r.append(bc.std() / g_std * 100)
        ord_raw_r.append(orr.std() / g_std * 100)
        ord_cal_r.append(oc.std() / g_std * 100)

    x = np.arange(len(names))
    w = 0.2
    fig, ax = plt.subplots(figsize=(10, 5))

    ax.bar(x - 1.5*w, base_raw_r, w, label='Baseline raw', color='#1f77b4', alpha=0.5)
    ax.bar(x - 0.5*w, base_cal_r, w, label='Baseline cal', color='#1f77b4', alpha=0.9)
    ax.bar(x + 0.5*w, ord_raw_r, w, label='+OrdRank raw', color='#d62728', alpha=0.5)
    ax.bar(x + 1.5*w, ord_cal_r, w, label='+OrdRank cal', color='#d62728', alpha=0.9)

    ax.axhline(100, color='gray', linestyle='--', linewidth=1, alpha=0.6)
    ax.set_ylabel('σ_pred / σ_gold (%)')
    ax.set_title('Arousal Spread Ratio: Raw vs Calibrated Across Datasets')
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.legend(loc='upper right', fontsize=9)
    ax.set_ylim(0, 140)

    # Add value labels
    for bars in [ax.containers[i] for i in range(4)]:
        for bar in bars:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 1,
                    f'{h:.0f}%', ha='center', va='bottom', fontsize=7.5)

    fig.tight_layout()
    fig.savefig(OUT_DIR / 'fig3b_raw_vs_cal_sigma.png', bbox_inches='tight')
    fig.savefig(OUT_DIR / 'fig3b_raw_vs_cal_sigma.pdf', bbox_inches='tight')
    print("Fig3b saved.")
    plt.close(fig)


# ============================================================
if __name__ == '__main__':
    fig1_arousal_distribution()
    fig1b_raw_vs_calibrated()
    fig2_va_scatter()
    fig3_cross_domain_sigma()
    fig3b_raw_vs_cal_sigma()
    fig4_per_region_error()
    fig5_ablation()
