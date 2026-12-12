import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import seaborn as sns
from scipy import stats

# ── 1. Carregar e filtrar dados (apenas round 1 e 2) ──────────────────────────
df = pd.read_csv("all_seasons.csv")
df_plot = df[df["draft_round"].isin(["1", "2"])].copy()
df_plot["draft_round"] = df_plot["draft_round"].map({"1": "1º Round", "2": "2º Round"})

grupo_1 = df[df["draft_round"] == "1"]["pts"]
grupo_2 = df[df["draft_round"] == "2"]["pts"]

# ── 2. Teste T de Welch (todos os dados) ──────────────────────────────────────
t_stat, p_value = stats.ttest_ind(grupo_1, grupo_2, equal_var=False)

# ── 3. Estilo ──────────────────────────────────────────────────────────────────
BG, CARD, BORDER = "#0d1117", "#161b22", "#30363d"
WHITE, MUTED     = "#e6edf3", "#8b949e"
GREEN, RED       = "#3fb950", "#f85149"
C1, C2           = "#58a6ff", "#f78166"   # azul p/ 1º, salmão p/ 2º

sns.set_theme(style="dark")

fig = plt.figure(figsize=(12, 8), facecolor=BG)
fig.suptitle(
    "Pontos por Jogo (PTS): 1º Round vs 2º Round do Draft\n(todos os dados)",
    color=WHITE, fontsize=15, fontweight="bold", y=0.98
)

ax = fig.add_axes([0.08, 0.10, 0.88, 0.78])
ax.set_facecolor(CARD)

ordem    = ["1º Round", "2º Round"]
palette  = {"1º Round": C1, "2º Round": C2}

# Violin
sns.violinplot(
    x="draft_round", y="pts",
    data=df_plot,
    order=ordem,
    palette=palette,
    inner=None,          # sem marcas internas — vamos desenhar o boxplot por cima
    linewidth=0,
    alpha=0.55,
    ax=ax,
    cut=0,               # não extrapola além dos dados reais
)

# Boxplot por cima (sem outliers)
sns.boxplot(
    x="draft_round", y="pts",
    data=df_plot,
    order=ordem,
    width=0.12,
    showfliers=False,
    boxprops=dict(facecolor="none", edgecolor=WHITE, linewidth=1.8),
    medianprops=dict(color=WHITE, linewidth=2.5),
    whiskerprops=dict(color=MUTED, linewidth=1.2),
    capprops=dict(color=MUTED, linewidth=1.2),
    ax=ax,
)

# Strip (jitter) por cima
sns.stripplot(
    x="draft_round", y="pts",
    data=df_plot,
    order=ordem,
    palette=palette,
    hue="draft_round",
    size=2.2, alpha=0.25, jitter=True,
    legend=False,
    ax=ax,
)

# Médias como diamante
for i, (grp, cor) in enumerate(zip([grupo_1, grupo_2], [C1, C2])):
    ax.scatter(i, grp.mean(), marker="D", s=70,
               color=WHITE, zorder=6, edgecolors=cor, linewidths=1.5)

# Anotação das médias e n
for i, (label, grp, cor) in enumerate(zip(ordem, [grupo_1, grupo_2], [C1, C2])):
    ax.text(i, grp.max() + 0.8,
            f"μ = {grp.mean():.2f}\nn = {len(grp):,}",
            ha="center", color=cor, fontsize=10, fontweight="bold")

ax.set_xlabel("Rodada do Draft", color=MUTED, fontsize=12, labelpad=10)
ax.set_ylabel("Pontos por Jogo (PTS)", color=MUTED, fontsize=12, labelpad=10)
ax.tick_params(colors=MUTED, labelsize=11)
ax.set_xticklabels(ordem, color=WHITE, fontsize=12, fontweight="bold")
ax.grid(axis="y", color=BORDER, linewidth=0.6, linestyle="--", alpha=0.5)
ax.set_axisbelow(True)
for sp in ax.spines.values():
    sp.set_edgecolor(BORDER)

plt.savefig("violin_pts_draft.png", dpi=180,
            bbox_inches="tight", facecolor=BG)
plt.show()
print(f"T = {t_stat:.4f}  |  p = {p_value:.2e}")