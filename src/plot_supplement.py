"""Replot S1 from stored correlations, or rebuild S1 and S2 with processed features."""

import argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable

from common import common_features, read_scenario
from paths import DATA_DIR, RESULTS_DIR

ROOT = RESULTS_DIR / "full519"
OUT = RESULTS_DIR / "supplement"
FIG = OUT / "figures"
plt.rcParams.update({"font.family": "DejaVu Sans", "pdf.fonttype": 42, "ps.fonttype": 42})


def load_correlations(features):
    table = pd.read_csv(ROOT / "tables/common_feature_spearman_correlation.csv", index_col=0)
    groups = pd.read_csv(ROOT / "tables/correlation_groups.csv")
    order = [f for members in groups.members for f in members.split(" | ")]
    if (len(order) != len(set(order)) or set(features) != set(order)
            or set(table.index) != set(order) or set(table.columns) != set(order)):
        raise ValueError("The saved correlation and group tables must cover the common panel")
    mapping = {f: row.group_id for row in groups.itertuples() for f in row.members.split(" | ")}
    return table.loc[features, features], groups, order, mapping


def label(name):
    return name.replace('_score', '').replace('_coding', '').replace('dbNSFP_', '')


def draw_correlation(corr, groups, order, mapping):
    ordered = corr.loc[order, order]
    ordered.to_csv(OUT / "correlation_matrix_ordered.csv")
    pd.DataFrame({
        "position": range(1, len(order) + 1),
        "group": [mapping[f] for f in order],
        "feature": order,
    }).to_csv(OUT / "correlation_plot_order.csv", index=False)

    fig, ax = plt.subplots(figsize=(11.5, 10))
    fig.subplots_adjust(left=.29, bottom=.29, right=.91, top=.94)
    image = ax.imshow(ordered, vmin=-1, vmax=1, cmap='RdBu_r', interpolation='nearest')
    ax.set_xticks(range(len(order)))
    ax.set_xticklabels([label(f) for f in order], rotation=90, fontsize=10)
    ax.set_yticks(range(len(order)))
    ax.set_yticklabels([mapping[f] + '  ' + label(f) for f in order], fontsize=10)
    ax.tick_params(length=0, pad=3)
    for end in np.cumsum(groups.n_features.values)[:-1]:
        ax.axhline(end - .5, color='white', lw=1)
        ax.axvline(end - .5, color='white', lw=1)
    cax = fig.add_axes([.935, .36, .018, .48])
    fig.colorbar(image, cax=cax).set_label('Spearman correlation', fontsize=10)
    ax.set_title('41 shared features ordered by the manuscript correlation groups',
                 fontsize=12, pad=12)
    fig.savefig(FIG / 'supp_correlation_41.pdf', bbox_inches='tight')
    fig.savefig(FIG / 'supp_correlation_41.png', dpi=300, bbox_inches='tight')
    fig.savefig(FIG / 'supp_correlation_41_preview.png', dpi=120, bbox_inches='tight')
    plt.close(fig)


def held_out_values(df, folds, features, stem):
    attributions, inputs = [], []
    for k in range(5):
        prefix = f"{stem}_fold{k}"
        values = pd.read_csv(ROOT / 'shap' / f'{prefix}_shap_values.csv', index_col='row_id')
        ids = folds.loc[folds.fold == k, 'row_id'].values
        if not np.array_equal(ids, values.index.values):
            raise ValueError(f"Unexpected held-out row order for {prefix}")
        medians = pd.read_csv(ROOT / 'preprocess' / f'{prefix}_median.csv', index_col='feature')
        frame = df.loc[ids, features].apply(pd.to_numeric, errors='coerce')
        attributions.append(values[features])
        inputs.append(frame.fillna(medians.train_median))
    values = pd.concat(attributions).sort_index()
    frame = pd.concat(inputs).sort_index()
    if not values.index.equals(frame.index) or not np.array_equal(values.index, np.arange(519)):
        raise ValueError(f"Expected a single held-out observation per variant for {stem}")
    return values, frame


def draw_beeswarm(df, folds, features):
    import shap

    fig, axes = plt.subplots(1, 3, figsize=(18, 7.4))
    fig.subplots_adjust(left=.15, right=.98, bottom=.13, top=.88, wspace=1.0)
    ranks = []
    models = [('VARITY', 'varity', 'log-odds'), ('MutScore', 'mutscore', 'probability'),
              ('MVP', 'mvp', 'probability')]
    for j, (name, stem, unit) in enumerate(models):
        values, frame = held_out_values(df, folds, features, stem)
        values.to_csv(OUT / f'{stem}_oof_shap_common41.csv')
        means = values.abs().mean().sort_values(ascending=False)
        for rank, (feature, mean) in enumerate(means.items(), 1):
            ranks.append({'model': name, 'rank': rank, 'feature': feature, 'mean_abs_shap': mean,
                          'displayed': rank <= 20, 'unit': unit})
        ax = axes[j]
        plt.sca(ax)
        np.random.seed(2025)
        explanation = shap.Explanation(values=values.values, data=frame.values,
                                       feature_names=[label(f) for f in features])
        shap.plots.beeswarm(explanation, max_display=20, show=False, plot_size=None,
                            color_bar=False, ax=ax, group_remaining_features=False, s=10)
        ax.set_title(f'{chr(65+j)}  {name}-derived\n519 held-out variants', fontsize=13, pad=14)
        ax.set_xlabel(f'SHAP value ({unit})', fontsize=11)
        ax.tick_params(axis='y', labelsize=10)
        ax.tick_params(axis='x', labelsize=10)
        ax.axvline(0, color='#777777', lw=.6, zorder=0)

    fig.suptitle('Five-fold held-out SHAP distributions: top 20 of 41 common features',
                 fontsize=15, y=.985)
    cax = fig.add_axes([.40, .045, .23, .012])
    scale = ScalarMappable(norm=Normalize(0, 1), cmap=shap.plots.colors.red_blue)
    bar = fig.colorbar(scale, cax=cax, orientation='horizontal')
    bar.set_ticks([0, 1])
    bar.set_ticklabels(['Low feature value', 'High feature value'])
    bar.ax.tick_params(labelsize=10, length=0)
    fig.text(.72, .04, 'Horizontal scales are model-specific', ha='center', fontsize=10)
    fig.savefig(FIG / 'supp_oof_shap_beeswarm.pdf')
    fig.savefig(FIG / 'supp_oof_shap_beeswarm.png', dpi=300)
    fig.savefig(FIG / 'supp_oof_shap_beeswarm_preview.png', dpi=110)
    plt.close(fig)
    pd.DataFrame(ranks).to_csv(OUT / 'beeswarm_feature_ranking.csv', index=False)
    print('Supplementary figures saved to', FIG)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--saved-s1", action="store_true",
                        help="Draw Figure S1 only from the two saved tables, without processed data.")
    args = parser.parse_args()
    features = common_features("full")
    saved, groups, order, mapping = load_correlations(features)
    FIG.mkdir(parents=True, exist_ok=True)
    if args.saved_s1:
        draw_correlation(saved, groups, order, mapping)
        print("Figure S1 saved to", FIG)
        return
    if not (DATA_DIR / "processed/canonical519.csv").is_file():
        parser.error("Recomputation and S2 require processed/canonical519.csv under PB_DATA_DIR. "
                     "Use --saved-s1 for the archived correlation heatmap alone.")
    from summarize_models import correlation_components
    df, folds, _ = read_scenario("full519")
    corr, _, recomputed, _ = correlation_components(df, features)
    if not np.allclose(corr.values, saved.values, rtol=0, atol=1e-12):
        raise ValueError("Recomputed correlations differ from the supplied table")
    if not recomputed[["group_id", "members"]].equals(groups[["group_id", "members"]]):
        raise ValueError("Recomputed groups differ from the supplied assignments")
    draw_correlation(corr, groups, order, mapping)
    draw_beeswarm(df, folds, features)


if __name__ == "__main__":
    main()
