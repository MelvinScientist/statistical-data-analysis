# =============================================================================
#  NBA DRAFT ANALYSIS — Pontos por Jogo: 1º Round vs 2º Round (n=30)
#  Teste Estatístico: Mann-Whitney U (não paramétrico)
#  Gráfico: Boxplot + Jitter (Strip Plot)
#   Autor: Melvin Pires
# =============================================================================
#
#  PERSONALIZAÇÃO RÁPIDA:
#  Todas as variáveis de estilo estão na secção "CONFIGURAÇÃO" abaixo.
#  Muda cores, fontes, títulos e caminhos sem tocar no código de análise.
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
import seaborn as sns
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH     = "all_seasons.csv"
COL_GROUP    = "draft_round"
COL_VALUE    = "pts"
GROUP_A      = "1"
GROUP_B      = "2"
LABEL_A      = "1º Round"
LABEL_B      = "2º Round"
XLABEL       = "Rodada do Draft"
YLABEL       = "Pontos por Jogo (PTS)"

# ── Amostragem ────────────────────────────────────────────────────────────────
N_SAMPLE     = 30          # tamanho de cada amostra
RANDOM_STATE = 42          # semente para reprodutibilidade

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_JITTER = f"Comparação de Pontos (PTS): 1º Draft vs 2º Draft (n={N_SAMPLE})"
TITLE_QQ     = "QQ Plot — Teste de Normalidade (amostras n=30)"

# ── Paleta de cores (fundo escuro) ───────────────────────────────────────────
BG           = "#0d1117"
CARD         = "#161b22"
BORDER       = "#30363d"
WHITE        = "#e6edf3"
MUTED        = "#8b949e"
C1           = "#58a6ff"   # cor do 1º Round (azul)
C2           = "#f78166"   # cor do 2º Round (salmão)
BOX_FACE     = "#21262d"   # fundo do boxplot
BOX_EDGE     = "#8b949e"   # bordo do boxplot

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY  = "DejaVu Sans"
TITLE_SIZE   = 14
AXIS_SIZE    = 12
TICK_SIZE    = 11
ANNOT_SIZE   = 10

# ── Resolução e ficheiros de saída ───────────────────────────────────────────
DPI          = 180
OUT_JITTER   = "jitter_1vs2_dark.png"
OUT_QQ       = "qqplot_jitter.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO E AMOSTRAGEM
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_PATH)

grupo_1 = df[df[COL_GROUP] == GROUP_A]
grupo_2 = df[df[COL_GROUP] == GROUP_B]

# Amostragem aleatória estratificada (reprodutível)
amostra_1 = grupo_1.sample(n=N_SAMPLE, random_state=RANDOM_STATE)
amostra_2 = grupo_2.sample(n=N_SAMPLE, random_state=RANDOM_STATE)

s1 = amostra_1[COL_VALUE].dropna()
s2 = amostra_2[COL_VALUE].dropna()

# Unir para o gráfico
df_plot = pd.concat([amostra_1, amostra_2]).copy()
df_plot[COL_GROUP] = df_plot[COL_GROUP].map({GROUP_A: LABEL_A, GROUP_B: LABEL_B})

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Mann-Whitney U ─────────────────────────────────────────────────────────────
#    Escolhido porque:
#      • Pelo menos um grupo não segue distribuição normal (Shapiro-Wilk, p < 0.05)
#      • Dois grupos independentes com mesmo tamanho de amostra (n=30 cada)
#      • Rácio de desvios padrão < 2 (≈ 1.32)
#    Fórmula: U = n1*n2 + n1*(n1+1)/2 - R1
u_stat, p_value = stats.mannwhitneyu(s1, s2, alternative='two-sided')

# ── Tamanho do efeito r = Z / sqrt(N) ─────────────────────────────────────────
from scipy.stats import norm as _norm
z_score  = _norm.ppf(p_value / 2)
effect_r = abs(z_score) / np.sqrt(len(s1) + len(s2))

print("=" * 55)
print("  RESULTADOS — MANN-WHITNEY U (amostras n=30)")
print("=" * 55)
print(f"  1º Round : n={len(s1)}  μ={s1.mean():.2f}  Md={s1.median():.2f}  σ={s1.std():.2f}")
print(f"  2º Round : n={len(s2)}  μ={s2.mean():.2f}  Md={s2.median():.2f}  σ={s2.std():.2f}")
print("-" * 55)
print(f"  U = {u_stat:.0f}")
print(f"  Z = {z_score:.4f}")
print(f"  p = {p_value:.4f}")
print(f"  r = {effect_r:.4f}  (tamanho do efeito)")
print("=" * 55)
print("  → Rejeita-se H0." if p_value < 0.05 else "  → Não se rejeita H0.")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — GRÁFICO: BOXPLOT + JITTER
# ─────────────────────────────────────────────────────────────────────────────

sns.set_theme(style="dark")
plt.rcParams["font.family"] = FONT_FAMILY

fig, ax = plt.subplots(figsize=(10, 6), facecolor=BG)
ax.set_facecolor(CARD)

ordem   = [LABEL_A, LABEL_B]
palette = {LABEL_A: C1, LABEL_B: C2}

# ── Boxplot (fundo escuro, sem outliers) ──────────────────────────────────────
sns.boxplot(
    x=COL_GROUP, y=COL_VALUE,
    data=df_plot, order=ordem,
    width=0.45,
    showfliers=False,
    boxprops    = dict(facecolor=BOX_FACE, edgecolor=BOX_EDGE, linewidth=1.6),
    medianprops = dict(color=WHITE,  linewidth=2.2),
    whiskerprops= dict(color=MUTED,  linewidth=1.2),
    capprops    = dict(color=MUTED,  linewidth=1.2),
    ax=ax
)

# ── Strip / Jitter ────────────────────────────────────────────────────────────
sns.stripplot(
    x=COL_GROUP, y=COL_VALUE,
    data=df_plot, order=ordem,
    hue=COL_GROUP, palette=palette,
    size=6, alpha=0.75, jitter=True,
    legend=False, ax=ax
)

# ── Médias como diamante ──────────────────────────────────────────────────────
for i, (grp, cor) in enumerate(zip([s1, s2], [C1, C2])):
    ax.scatter(i, grp.mean(), marker="D", s=70,
               color=WHITE, zorder=6, edgecolors=cor, linewidths=1.5)

# ── Anotações μ, Md, n ────────────────────────────────────────────────────────
for i, (grp, cor) in enumerate(zip([s1, s2], [C1, C2])):
    ax.text(i, grp.max() + 0.8,
            f"μ={grp.mean():.1f}  Md={grp.median():.1f}\nn={len(grp)}",
            ha="center", color=cor, fontsize=ANNOT_SIZE, fontweight="bold")

# ── Caixa de resultado do teste ───────────────────────────────────────────────
sig = ("p < 0.001 ***" if p_value < 0.001 else
       "p < 0.01 **"   if p_value < 0.01  else
       "p < 0.05 *"    if p_value < 0.05  else
       "p ≥ 0.05 ns")
ax.annotate(
    f"Mann-Whitney  U = {u_stat:.0f}\n{sig}",
    xy=(0.5, 0.97), xycoords="axes fraction",
    ha="center", va="top", color=WHITE, fontsize=10,
    bbox=dict(boxstyle="round,pad=0.4", facecolor=BORDER, edgecolor=MUTED, alpha=0.85)
)

# ── Estilos ───────────────────────────────────────────────────────────────────
ax.set_title(TITLE_JITTER, color=WHITE, fontsize=TITLE_SIZE, fontweight="bold", pad=14)
ax.set_xlabel(XLABEL, color=MUTED, fontsize=AXIS_SIZE, labelpad=10)
ax.set_ylabel(YLABEL, color=MUTED, fontsize=AXIS_SIZE, labelpad=10)
ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
ax.xaxis.set_major_locator(mticker.FixedLocator([0, 1]))
ax.xaxis.set_major_formatter(mticker.FixedFormatter(ordem))
for lbl in ax.get_xticklabels():
    lbl.set_color(WHITE); lbl.set_fontsize(AXIS_SIZE); lbl.set_fontweight("bold")
ax.grid(axis="y", color=BORDER, linewidth=0.6, linestyle="--", alpha=0.5)
ax.set_axisbelow(True)
for sp in ax.spines.values():
    sp.set_edgecolor(BORDER)

plt.tight_layout()
plt.savefig(OUT_JITTER, dpi=DPI, bbox_inches="tight", facecolor=BG)
plt.show()
print(f"\nGráfico guardado: {OUT_JITTER}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT
# ─────────────────────────────────────────────────────────────────────────────

fig2, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE, fontweight="bold", y=1.02)

for ax_qq, grp, cor, label in zip(axes, [s1, s2], [C1, C2], [LABEL_A, LABEL_B]):
    ax_qq.set_facecolor(CARD)
    (osm, osr), (slope, intercept, r) = stats.probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle="--", label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.6, s=40, zorder=3)
    ax_qq.text(0.05, 0.93, f"R² = {r**2:.4f}",
               transform=ax_qq.transAxes, color=WHITE, fontsize=10, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER, edgecolor=MUTED, alpha=0.85))
    # Shapiro p-value
    _, p_sw = stats.shapiro(grp)
    normal_str = "Normal ✓" if p_sw >= 0.05 else "Não Normal ✗"
    ax_qq.text(0.05, 0.82, f"Shapiro p={p_sw:.4f}\n{normal_str}",
               transform=ax_qq.transAxes, color=cor, fontsize=9,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER, edgecolor=MUTED, alpha=0.85))
    ax_qq.set_title(label, color=cor, fontsize=AXIS_SIZE, fontweight="bold", pad=10)
    ax_qq.set_xlabel("Quantis Teóricos (Normal)", color=MUTED, fontsize=10)
    ax_qq.set_ylabel("Quantis Observados", color=MUTED, fontsize=10)
    ax_qq.tick_params(colors=MUTED, labelsize=9)
    ax_qq.grid(color=BORDER, linewidth=0.5, linestyle="--", alpha=0.5)
    ax_qq.set_axisbelow(True)
    for sp in ax_qq.spines.values():
        sp.set_edgecolor(BORDER)
    ax_qq.legend(framealpha=0, labelcolor=MUTED, fontsize=9)

plt.tight_layout()
plt.savefig(OUT_QQ, dpi=DPI, bbox_inches="tight", facecolor=BG)
plt.show()
print(f"QQ Plot guardado: {OUT_QQ}")
