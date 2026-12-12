# =============================================================================
#  TEEN MENTAL HEALTH — Correlograma de Spearman
#  Variáveis: sleep_hours, stress_level, depression_label
#  Teste Estatístico: Correlação de Spearman
#  Gráfico: Heatmap (Correlograma)
#  Autor: Melvin Pires
# =============================================================================
#
#  PERSONALIZAÇÃO RÁPIDA:
#  Todas as variáveis de estilo estão na secção "CONFIGURAÇÃO" abaixo.
#  Muda cores, fontes, títulos e caminhos sem tocar no código de análise.
#
#  NOTA METODOLÓGICA:
#  Spearman é o teste correto por natureza das variáveis — não por falta de
#  alternativa. depression_label é binária (nunca normalizável), stress_level
#  é ordinal (escala 1-10). Pearson não é adequado para estas estruturas.
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "Teen_Mental_Health_Dataset.csv"
COLS          = ["sleep_hours", "stress_level", "depression_label"]
LABELS_PT     = ["Horas de Sono", "Nível de Stress", "Rótulo de Depressão"]

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_HEAT    = "Matriz de Correlação de Spearman\nSono, Stress e Depressão em Adolescentes"
TITLE_QQ      = "QQ Plot — Teste de Normalidade (universo completo)"
CBAR_LABEL    = "Coeficiente de Spearman"

# ── Paleta de cores (fundo escuro) ────────────────────────────────────────────
BG_COLOR      = "#0d1117"
CARD_COLOR    = "#161b22"
BORDER_COLOR  = "#30363d"
WHITE         = "#e6edf3"
MUTED         = "#8b949e"
CMAP          = "coolwarm"     # divergente: azul (neg) → vermelho (pos)
ANNOT_COLOR   = "#0d1117"      # cor do texto dentro das células

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY   = "DejaVu Sans"
TITLE_SIZE    = 13
AXIS_SIZE     = 11
TICK_SIZE     = 10
ANNOT_SIZE    = 14

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI           = 180
OUT_HEAT      = "correlograma_spearman_dark.png"
OUT_QQ        = "qqplot_mental_health.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO E PREPARAÇÃO
# ─────────────────────────────────────────────────────────────────────────────

df     = pd.read_csv(CSV_PATH)
df_sel = df[COLS].dropna()
n      = len(df_sel)

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Correlação de Spearman ────────────────────────────────────────────────────
#    Escolhido porque:
#      • depression_label é binária (0/1) — nunca normalizável, Pearson inadequado
#      • stress_level é ordinal (escala inteira 1-10) — Spearman é estruturalmente
#        mais adequado para variáveis ordinais
#      • sleep_hours não segue distribuição normal (Shapiro p ≈ 0)
#      • Spearman baseia-se nos ranks, não nas magnitudes — robusto a outliers
#    Fórmula: ρ = 1 − [6 × Σdᵢ²] / [n(n²−1)]
#             onde dᵢ = diferença entre ranks do par (xᵢ, yᵢ)
corr_matrix = df_sel.corr(method="spearman")

# ── p-values par a par ────────────────────────────────────────────────────────
pares = [
    (COLS[0], COLS[1]),
    (COLS[0], COLS[2]),
    (COLS[1], COLS[2]),
]

resultados = {}
for a, b in pares:
    r, p = stats.spearmanr(df_sel[a], df_sel[b])
    resultados[(a, b)] = (r, p)

print("=" * 60)
print("  RESULTADOS — CORRELAÇÃO DE SPEARMAN")
print("=" * 60)
print(f"  n = {n}  (universo completo)")
print("-" * 60)
for (a, b), (r, p) in resultados.items():
    sig = ("***" if p < 0.001 else "**" if p < 0.01 else
           "*"   if p < 0.05  else "ns")
    print(f"  {a:15} × {b:20}: r={r:+.4f}  p={p:.6f}  {sig}")
print("=" * 60)

# ── Matriz de significância para anotação ────────────────────────────────────
sig_matrix = pd.DataFrame("", index=COLS, columns=COLS)
for (a, b), (r, p) in resultados.items():
    sig = ("***" if p < 0.001 else "**" if p < 0.01 else
           "*"   if p < 0.05  else "")
    sig_matrix.loc[a, b] = sig
    sig_matrix.loc[b, a] = sig

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — HEATMAP CORRELOGRAMA
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams["font.family"] = FONT_FAMILY

fig, ax = plt.subplots(figsize=(7, 5.5), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

# ── Heatmap base ──────────────────────────────────────────────────────────────
hm = sns.heatmap(
    corr_matrix,
    annot=True,
    fmt=".2f",
    cmap=CMAP,
    vmin=-1, vmax=1,
    linewidths=0.8,
    linecolor=BG_COLOR,
    square=True,
    annot_kws={"size": ANNOT_SIZE, "weight": "bold", "color": ANNOT_COLOR},
    ax=ax,
)

# ── Anotação de significância (*** / ** / *) em cada célula ───────────────────
for i, row in enumerate(COLS):
    for j, col in enumerate(COLS):
        if i != j:
            sig_txt = sig_matrix.loc[row, col]
            if sig_txt:
                ax.text(j + 0.5, i + 0.82, sig_txt,
                        ha="center", va="center",
                        fontsize=9, color=ANNOT_COLOR, fontweight="bold")

# ── Eixos ─────────────────────────────────────────────────────────────────────
ax.set_xticklabels(LABELS_PT, rotation=30, ha="right",
                   fontsize=AXIS_SIZE, color=WHITE)
ax.set_yticklabels(LABELS_PT, rotation=0,
                   fontsize=AXIS_SIZE, color=WHITE)
ax.tick_params(colors=MUTED, length=0)

# ── Barra de cores ────────────────────────────────────────────────────────────
cbar = ax.collections[0].colorbar
cbar.set_label(CBAR_LABEL, fontsize=10, color=MUTED)
cbar.ax.yaxis.set_tick_params(color=MUTED, labelcolor=MUTED)
cbar.outline.set_edgecolor(BORDER_COLOR)

# ── Título ────────────────────────────────────────────────────────────────────
ax.set_title(TITLE_HEAT, fontsize=TITLE_SIZE, fontweight="bold",
             color=WHITE, pad=16)

# ── Legenda de significância ──────────────────────────────────────────────────
fig.text(0.01, 0.01,
         "*** p < 0.001   ** p < 0.01   * p < 0.05",
         fontsize=8, color=MUTED, style="italic")

plt.tight_layout()
plt.savefig(OUT_HEAT, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print(f"\nGráfico guardado: {OUT_HEAT}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT (3 variáveis)
# ─────────────────────────────────────────────────────────────────────────────

COLS_COLORS = ["#58a6ff", "#f78166", "#3fb950"]

fig2, axes2 = plt.subplots(1, 3, figsize=(15, 5), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight="bold", y=1.02)

for ax_qq, col, label, cor in zip(axes2, COLS, LABELS_PT, COLS_COLORS):
    grp = df_sel[col].values
    ax_qq.set_facecolor(CARD_COLOR)

    (osm, osr), (slope, intercept, r) = stats.probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle="--",
               label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.25, s=5, zorder=3)

    # R²
    ax_qq.text(0.05, 0.93, f"R² = {r**2:.4f}",
               transform=ax_qq.transAxes, color=WHITE,
               fontsize=10, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))
    # Shapiro
    _, p_sw = stats.shapiro(pd.Series(grp).sample(min(300, len(grp)), random_state=42))
    normal_str = "Normal ✓" if p_sw >= 0.05 else "Não Normal ✗"
    ax_qq.text(0.05, 0.81, f"Shapiro p={p_sw:.4f}\n{normal_str}",
               transform=ax_qq.transAxes, color=cor, fontsize=9,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))

    ax_qq.set_title(label, color=cor, fontsize=11, fontweight="bold", pad=10)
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
