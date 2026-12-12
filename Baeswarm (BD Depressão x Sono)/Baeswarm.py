# =============================================================================
#  TEEN MENTAL HEALTH — Horas de Sono por Diagnóstico de Depressão
#  Teste Estatístico: Mann-Whitney U (não paramétrico)
#  Gráfico: Beeswarm Plot
#  Autor: Melvin Pires
# =============================================================================
#
#  PERSONALIZAÇÃO RÁPIDA:
#  Todas as variáveis de estilo estão na secção "CONFIGURAÇÃO" abaixo.
#  Muda cores, fontes, títulos e caminhos sem tocar no código de análise.
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "Teen_Mental_Health_Dataset.csv"
COL_GROUP     = "depression_label"
COL_VALUE     = "sleep_hours"
GROUP_0       = 0
GROUP_1       = 1
LABEL_0       = "Sem Depressão"
LABEL_1       = "Com Depressão"

# ── Amostragem ────────────────────────────────────────────────────────────────
N_SAMPLE      = 30
RANDOM_STATE  = 42

# ── Jitter ────────────────────────────────────────────────────────────────────
JITTER_RANGE  = 0.13    # dispersão horizontal dos pontos

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_MAIN    = "Horas de Sono por Diagnóstico de Depressão"
TITLE_SUB     = f"Amostragem aleatória  n={N_SAMPLE} por grupo  ·  Beeswarm Plot"
TITLE_QQ      = "QQ Plot — Teste de Normalidade (amostras n=30)"
YLABEL        = "Horas de Sono"

# ── Paleta de cores ───────────────────────────────────────────────────────────
BG_COLOR      = "#0d1117"
CARD_COLOR    = "#161b22"
BORDER_COLOR  = "#30363d"
WHITE         = "#e6edf3"
MUTED         = "#8b949e"
C0            = "#58a6ff"    # Sem Depressão — azul
C1            = "#f78166"    # Com Depressão — salmão

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY   = "DejaVu Sans"
TITLE_SIZE    = 16
SUBTITLE_SIZE = 10
AXIS_SIZE     = 12
TICK_SIZE     = 11
ANNOT_SIZE    = 11

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI           = 180
OUT_BEES      = "beeswarm_dark.png"
OUT_QQ        = "qqplot_beeswarm.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO E AMOSTRAGEM
# ─────────────────────────────────────────────────────────────────────────────

df   = pd.read_csv(CSV_PATH)
all0 = df[df[COL_GROUP] == GROUP_0][COL_VALUE].dropna()
all1 = df[df[COL_GROUP] == GROUP_1][COL_VALUE].dropna()

s0 = all0.sample(N_SAMPLE, random_state=RANDOM_STATE).values
s1 = all1.sample(N_SAMPLE, random_state=RANDOM_STATE).values

med0, med1 = np.median(s0), np.median(s1)
mu0,  mu1  = s0.mean(),     s1.mean()

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Normalidade ───────────────────────────────────────────────────────────────
_, p_sw0 = stats.shapiro(s0)
_, p_sw1 = stats.shapiro(s1)

# ── Mann-Whitney U ─────────────────────────────────────────────────────────────
#    Escolhido porque:
#      • Ambos os grupos não normais (Shapiro p < 0,05)
#      • 2 grupos independentes com amostras iguais (n=30)
#      • Rácio σ ≈ 2,50 > 2× — heterogeneidade elevada reforça escolha
#    Fórmula: U = n1·n2 + n1(n1+1)/2 − R1
u_stat, p_val = stats.mannwhitneyu(s0, s1, alternative="two-sided")

from scipy.stats import norm as _n
z_score  = _n.ppf(p_val / 2)
effect_r = abs(z_score) / np.sqrt(N_SAMPLE * 2)

print("=" * 55)
print("  RESULTADOS — MANN-WHITNEY U")
print("=" * 55)
print(f"  {LABEL_0:18}: n={N_SAMPLE}  μ={mu0:.2f}h  Md={med0:.2f}h  σ={s0.std():.2f}")
print(f"  {LABEL_1:18}: n={N_SAMPLE}  μ={mu1:.2f}h  Md={med1:.2f}h  σ={s1.std():.2f}")
print(f"  Rácio σ: {s0.std()/s1.std():.2f}x")
print("-" * 55)
print(f"  U = {u_stat:.0f}")
print(f"  Z = {z_score:.4f}")
print(f"  p = {p_val:.2e}")
print(f"  r = {effect_r:.4f}  (tamanho do efeito — grande)")
print("=" * 55)
print(f"  → {'Rejeita H0.' if p_val < 0.05 else 'Não se rejeita H0.'}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — BEESWARM PLOT
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams["font.family"] = FONT_FAMILY

fig, ax = plt.subplots(figsize=(12, 9), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

# ── Jitter ────────────────────────────────────────────────────────────────────
np.random.seed(RANDOM_STATE)
j0 = np.random.uniform(-JITTER_RANGE, JITTER_RANGE, N_SAMPLE)
j1 = np.random.uniform(-JITTER_RANGE, JITTER_RANGE, N_SAMPLE)

# ── Pontos ────────────────────────────────────────────────────────────────────
ax.scatter(0 + j0, s0, color=C0, alpha=0.85, s=65,
           zorder=3, linewidths=0.3, edgecolors=WHITE)
ax.scatter(1 + j1, s1, color=C1, alpha=0.85, s=65,
           zorder=3, linewidths=0.3, edgecolors=WHITE)

# ── Linhas de mediana (branco) e média (tracejado colorido) ───────────────────
ax.hlines(med0, -0.35,  0.35, colors=WHITE, linewidths=2.5, zorder=4)
ax.hlines(med1,  0.65,  1.35, colors=WHITE, linewidths=2.5, zorder=4)
ax.hlines(mu0,  -0.35,  0.35, colors=C0, linewidths=1.5,
          linestyles="--", zorder=4)
ax.hlines(mu1,   0.65,  1.35, colors=C1, linewidths=1.5,
          linestyles="--", zorder=4)

# ── Anotações de mediana e média ──────────────────────────────────────────────
ax.text(0.42, med0 + 0.03, f"Md = {med0:.1f}h",
        color=WHITE, fontsize=ANNOT_SIZE, va="bottom")
ax.text(0.42, mu0  - 0.12, f"μ = {mu0:.2f}h",
        color=C0,   fontsize=ANNOT_SIZE, va="top")
ax.text(1.37, med1 + 0.03, f"Md = {med1:.1f}h",
        color=WHITE, fontsize=ANNOT_SIZE, va="bottom")
ax.text(1.37, mu1  - 0.12, f"μ = {mu1:.2f}h",
        color=C1,   fontsize=ANNOT_SIZE, va="top")

# ── Contagens por grupo ───────────────────────────────────────────────────────
ax.text(0, 3.75, f"n = {N_SAMPLE}", color=MUTED, ha="center", fontsize=ANNOT_SIZE)
ax.text(1, 3.75, f"n = {N_SAMPLE}", color=MUTED, ha="center", fontsize=ANNOT_SIZE)

# ── Estilos ───────────────────────────────────────────────────────────────────
ax.yaxis.grid(True, color=BORDER_COLOR, linewidth=0.8, zorder=0)
ax.set_axisbelow(True)
ax.spines[:].set_visible(False)
ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
ax.set_ylim(3.6, 10.3)
ax.set_xlim(-0.6, 1.8)
ax.set_xticks([0, 1])
ax.set_xticklabels(
    [f"{LABEL_0}\n(n={N_SAMPLE})", f"{LABEL_1}\n(n={N_SAMPLE})"],
    color=WHITE, fontsize=AXIS_SIZE, fontweight="bold"
)
ax.set_ylabel(YLABEL, color=WHITE, fontsize=AXIS_SIZE, labelpad=10)

# ── Títulos ───────────────────────────────────────────────────────────────────
ax.set_title(TITLE_MAIN, color=WHITE, fontsize=TITLE_SIZE,
             fontweight="bold", pad=28)
ax.text(0.5, 1.04, TITLE_SUB, transform=ax.transAxes,
        ha="center", color=MUTED, fontsize=SUBTITLE_SIZE)

# ── Legenda ───────────────────────────────────────────────────────────────────
legend_handles = [
    plt.Line2D([0], [0], color=WHITE, lw=2.5, label="— Mediana"),
    plt.Line2D([0], [0], color=MUTED,  lw=1.5, linestyle="--", label="-- Média"),
]
ax.legend(handles=legend_handles, loc="upper right", frameon=True,
          facecolor=CARD_COLOR, edgecolor=BORDER_COLOR,
          labelcolor=WHITE, fontsize=10, handlelength=2.5)

plt.tight_layout()
plt.savefig(OUT_BEES, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
print(f"Gráfico guardado: {OUT_BEES}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT
# ─────────────────────────────────────────────────────────────────────────────

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight="bold", y=1.02)

for ax_qq, grp, cor, label, p_sw in zip(
    axes2, [s0, s1], [C0, C1],
    [LABEL_0, LABEL_1], [p_sw0, p_sw1]
):
    ax_qq.set_facecolor(CARD_COLOR)
    (osm, osr), (slope, intercept, r) = stats.probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle="--",
               label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.6, s=40, zorder=3)
    ax_qq.text(0.05, 0.93, f"R² = {r**2:.4f}",
               transform=ax_qq.transAxes, color=WHITE,
               fontsize=10, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))
    normal_str = "Normal ✓" if p_sw >= 0.05 else "Não Normal ✗"
    ax_qq.text(0.05, 0.81, f"Shapiro p={p_sw:.4f}\n{normal_str}",
               transform=ax_qq.transAxes, color=cor, fontsize=9,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))
    ax_qq.set_title(label, color=cor, fontsize=12, fontweight="bold", pad=10)
    ax_qq.set_xlabel("Quantis Teóricos (Normal)", color=MUTED, fontsize=10)
    ax_qq.set_ylabel("Quantis Observados", color=MUTED, fontsize=10)
    ax_qq.tick_params(colors=MUTED, labelsize=9)
    ax_qq.grid(color=BORDER_COLOR, linewidth=0.5, linestyle="--", alpha=0.5)
    ax_qq.set_axisbelow(True)
    for sp in ax_qq.spines.values():
        sp.set_edgecolor(BORDER_COLOR)
    ax_qq.legend(framealpha=0, labelcolor=MUTED, fontsize=9)

plt.tight_layout()
plt.savefig(OUT_QQ, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
print(f"QQ Plot guardado: {OUT_QQ}")
