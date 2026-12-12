# =============================================================================
#  TEEN MENTAL HEALTH — Stress vs Horas de Sono
#  Teste Estatístico: Correlação de Spearman
#  Gráfico: KDE 2D Preenchido
#   Autor: Melvin Pires
# =============================================================================
#
#  PERSONALIZAÇÃO RÁPIDA:
#  Todas as variáveis de estilo estão na secção "CONFIGURAÇÃO" abaixo.
#  Muda cores, fontes, títulos e caminhos sem tocar no código de análise.
#
#  NOTA METODOLÓGICA:
#  Spearman é o teste mais coerente com o gráfico KDE 2D — mede a associação
#  entre as variáveis na sua escala original, sem perda de informação por
#  categorização. stress_level é ordinal (1-10), sleep_hours é contínua,
#  ambas não normais (Shapiro p ≈ 0) → Pearson inaplicável.
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
import seaborn as sns
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "Teen_Mental_Health_Dataset.csv"
COL_X         = "stress_level"
COL_Y         = "sleep_hours"
LABEL_X       = "Nível de Stress"
LABEL_Y       = "Horas de Sono"

# ── KDE 2D ───────────────────────────────────────────────────────────────────
KDE_THRESH    = 0.02    # corta regiões de densidade muito baixa
KDE_LEVELS    = 20      # número de níveis de preenchimento
KDE_LINE_LVL  = 12      # número de linhas de contorno
KDE_ALPHA     = 0.95
KDE_CMAP      = "mako_r"

# ── Anotação de insight ───────────────────────────────────────────────────────
ANNOT_TEXT    = "Alta concentração:\nbaixo stress + sono regular"
ANNOT_XY      = (2.5, 7.2)   # ponta da seta
ANNOT_XYTEXT  = (6.0, 8.0)   # posição do texto

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_MAIN    = "Relação entre Nível de Stress e Horas de Sono"
TITLE_QQ      = "QQ Plot — Teste de Normalidade"
CBAR_LABEL    = "Densidade relativa"

# ── Paleta de cores ───────────────────────────────────────────────────────────
BG_COLOR      = "#0d1117"
CARD_COLOR    = "#161b22"
BORDER_COLOR  = "#30363d"
WHITE         = "#e6edf3"
MUTED         = "#8b949e"
MUTED2        = "#a0aec0"
C_X           = "#58a6ff"    # cor stress (QQ Plot)
C_Y           = "#f78166"    # cor sono   (QQ Plot)

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY   = "DejaVu Sans"
TITLE_SIZE    = 15
AXIS_SIZE     = 12
TICK_SIZE     = 10

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI           = 180
OUT_KDE       = "kde2d_stress_sleep_dark.png"
OUT_QQ        = "qqplot_stress_sleep.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_PATH)
df_sel = df[[COL_X, COL_Y]].dropna()
n = len(df_sel)

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Normalidade ───────────────────────────────────────────────────────────────
_, p_sw_x = stats.shapiro(df_sel[COL_X].sample(min(300, n), random_state=42))
_, p_sw_y = stats.shapiro(df_sel[COL_Y].sample(min(300, n), random_state=42))

# ── Correlação de Spearman ────────────────────────────────────────────────────
#    Escolhido porque:
#      • stress_level é ordinal (escala inteira 1-10) — Spearman adequado para ordinais
#      • sleep_hours não segue distribuição normal (Shapiro p ≈ 0)
#      • Spearman é coerente com o KDE 2D — trabalha nas escalas originais
#      • Mede associação monotónica sem pressupor linearidade
#    Fórmula: ρ = 1 − [6 × Σdᵢ²] / [n(n²−1)]
r_spearman, p_spearman = stats.spearmanr(df_sel[COL_X], df_sel[COL_Y])

print("=" * 55)
print("  RESULTADOS — CORRELAÇÃO DE SPEARMAN")
print("=" * 55)
print(f"  n = {n}  (universo completo)")
print(f"  {COL_X:20}: μ={df_sel[COL_X].mean():.2f}  "
      f"Md={df_sel[COL_X].median():.2f}  σ={df_sel[COL_X].std():.2f}")
print(f"  {COL_Y:20}: μ={df_sel[COL_Y].mean():.2f}  "
      f"Md={df_sel[COL_Y].median():.2f}  σ={df_sel[COL_Y].std():.2f}")
print(f"  Shapiro {COL_X}: p={p_sw_x:.6f} {'✅' if p_sw_x>=0.05 else '❌'}")
print(f"  Shapiro {COL_Y}: p={p_sw_y:.6f} {'✅' if p_sw_y>=0.05 else '❌'}")
print("-" * 55)
print(f"  ρ = {r_spearman:.4f}")
print(f"  p = {p_spearman:.6f}")
print("=" * 55)
print(f"  → {'Rejeita H0.' if p_spearman < 0.05 else 'Não se rejeita H0.'}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — KDE 2D
# ─────────────────────────────────────────────────────────────────────────────

sns.set_theme(style="dark", font_scale=1.1)
plt.rcParams["font.family"] = FONT_FAMILY

fig, ax = plt.subplots(figsize=(10, 7), facecolor=BG_COLOR)
ax.set_facecolor(BG_COLOR)

# ── KDE preenchido ────────────────────────────────────────────────────────────
sns.kdeplot(
    data=df_sel, x=COL_X, y=COL_Y,
    fill=True, cmap=KDE_CMAP,
    thresh=KDE_THRESH, levels=KDE_LEVELS,
    alpha=KDE_ALPHA, ax=ax,
)

# ── Contornos sobre o preenchimento ──────────────────────────────────────────
sns.kdeplot(
    data=df_sel, x=COL_X, y=COL_Y,
    fill=False, color=WHITE,
    linewidths=0.4, alpha=0.25,
    levels=KDE_LINE_LVL, ax=ax,
)

# ── Colorbar ─────────────────────────────────────────────────────────────────
sm = plt.cm.ScalarMappable(cmap=KDE_CMAP)
sm.set_array([])
cbar = fig.colorbar(sm, ax=ax, pad=0.02, fraction=0.035)
cbar.set_label(CBAR_LABEL, color=WHITE, labelpad=12, fontsize=11)
cbar.ax.yaxis.set_tick_params(color=MUTED)
plt.setp(cbar.ax.yaxis.get_ticklabels(), color=MUTED, fontsize=9)
cbar.outline.set_edgecolor(BORDER_COLOR)

# ── Anotação de insight ───────────────────────────────────────────────────────
ax.annotate(
    ANNOT_TEXT,
    xy=ANNOT_XY, xytext=ANNOT_XYTEXT,
    fontsize=9, color=WHITE,
    arrowprops=dict(arrowstyle="->", color=MUTED, lw=1),
    ha="center",
)

# ── Anotação do resultado Spearman ────────────────────────────────────────────
sig = ("p < 0.001 ***" if p_spearman < 0.001 else
       "p < 0.01 **"   if p_spearman < 0.01  else
       "p < 0.05 *"    if p_spearman < 0.05  else
       "p ≥ 0.05 ns")
ax.annotate(
    f"Spearman  ρ = {r_spearman:.3f}\n{sig}",
    xy=(0.02, 0.97), xycoords="axes fraction",
    ha="left", va="top", color=WHITE, fontsize=10,
    bbox=dict(boxstyle="round,pad=0.4", facecolor=BORDER_COLOR,
              edgecolor=MUTED, alpha=0.88)
)

# ── Títulos e eixos ───────────────────────────────────────────────────────────
ax.set_title(TITLE_MAIN, color=WHITE, fontsize=TITLE_SIZE,
             fontweight="bold", pad=18)
ax.set_xlabel(LABEL_X, color=MUTED2, fontsize=AXIS_SIZE, labelpad=10)
ax.set_ylabel(LABEL_Y, color=MUTED2, fontsize=AXIS_SIZE, labelpad=10)
ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
for sp in ax.spines.values():
    sp.set_edgecolor(BORDER_COLOR)
ax.grid(True, color=BORDER_COLOR, linewidth=0.5, linestyle="--", alpha=0.6)
ax.set_axisbelow(True)

plt.tight_layout()
plt.savefig(OUT_KDE, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print(f"\nGráfico guardado: {OUT_KDE}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT
# ─────────────────────────────────────────────────────────────────────────────

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight="bold", y=1.02)

for ax_qq, col, cor, label, p_sw in zip(
    axes2,
    [COL_X, COL_Y],
    [C_X, C_Y],
    [LABEL_X, LABEL_Y],
    [p_sw_x, p_sw_y]
):
    grp = df_sel[col].values
    ax_qq.set_facecolor(CARD_COLOR)
    (osm, osr), (slope, intercept, r) = stats.probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle="--",
               label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.25, s=6, zorder=3)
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
plt.show()
print(f"QQ Plot guardado: {OUT_QQ}")
