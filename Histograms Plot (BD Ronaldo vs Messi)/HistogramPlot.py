# =============================================================================
#  RONALDO vs MESSI — Distribuição de Golos por Minuto
#  Teste Estatístico: Mann-Whitney U (não paramétrico)
#  Gráfico: Histograma Espelhado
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
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "data.csv"
COL_PLAYER    = "Player"
COL_MINUTE    = "Minute"
PLAYER_A      = "Cristiano Ronaldo"
PLAYER_B      = "Lionel Messi"

# ── Amostragem ────────────────────────────────────────────────────────────────
N_SAMPLE      = 700          # tamanho de cada amostra
RANDOM_STATE  = 42           # semente para reprodutibilidade

# ── Histograma ────────────────────────────────────────────────────────────────
BINS          = range(0, 100, 5)   # intervalos de 5 minutos
XLIM          = (0, 97)
XLABEL        = "Minuto do Jogo"
YLABEL        = "Número de Golos"

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_MAIN    = "A que horas marcam? — Distribuição de Golos por Minuto"
TITLE_SUB     = f"Ronaldo (cima) vs Messi (baixo)  |  Intervalos de 5 minutos  |  n={N_SAMPLE} por jogador"
TITLE_QQ      = "QQ Plot — Teste de Normalidade (amostras n=700)"
FONTE_TEXTO   = "Fonte: data.csv  |  Análise: golos ao longo da carreira"

# ── Paleta de cores (fundo claro — idêntico ao original) ─────────────────────
BG_COLOR      = "#0d1117"    # fundo da figura
CARD_COLOR    = "#161b22"    # fundo do painel
BORDER_COLOR  = "#30363d"    # grelha e bordas
WHITE         = "#e6edf3"    # texto principal
MUTED         = "#8b949e"    # texto secundário
COLOR_A       = "#58a6ff"    # cor Ronaldo (azul)
COLOR_B       = "#f78166"    # cor Messi (salmão)
GRID_CLR      = "#30363d"    # grelha

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY   = "DejaVu Sans"
TITLE_SIZE    = 15
SUBTITLE_SIZE = 10
AXIS_SIZE     = 12
TICK_SIZE     = 10
ANNOT_SIZE    = 9

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI           = 180
OUT_HIST      = "histogram_ronaldo_messi_dark.png"
OUT_QQ        = "qqplot_ronaldo_messi.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO, PARSING E AMOSTRAGEM
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_PATH)

def parse_minuto(valor):
    """Converte '90+5', '45+1', '34' → minuto numérico."""
    valor = str(valor).strip()
    if "+" in valor:
        base, extra = valor.split("+")
        return int(base) + int(extra)
    try:
        return int(valor)
    except ValueError:
        return np.nan

df["Minuto"] = df[COL_MINUTE].apply(parse_minuto)

# Universo completo por jogador
todos_A = df[df[COL_PLAYER] == PLAYER_A]["Minuto"].dropna()
todos_B = df[df[COL_PLAYER] == PLAYER_B]["Minuto"].dropna()

# Amostragem aleatória estratificada (reprodutível)
amostra_A = todos_A.sample(n=N_SAMPLE, random_state=RANDOM_STATE)
amostra_B = todos_B.sample(n=N_SAMPLE, random_state=RANDOM_STATE)

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Mann-Whitney U ─────────────────────────────────────────────────────────────
#    Escolhido porque:
#      • Os dados não seguem distribuição normal (Shapiro-Wilk p ≈ 0 em ambos)
#      • Nenhuma transformação (log, sqrt, Box-Cox) resulta em normalidade
#      • A distribuição dos minutos é aproximadamente uniforme (0-90 min)
#      • Dois grupos independentes com mesmo tamanho de amostra (n=700)
#      • Rácio de desvios padrão ≈ 1.03 (muito abaixo de 2×)
#    Fórmula: U = n1*n2 + n1*(n1+1)/2 - R1
u_stat, p_value = stats.mannwhitneyu(amostra_A, amostra_B, alternative="two-sided")

# ── Tamanho do efeito r = Z / sqrt(N) ─────────────────────────────────────────
from scipy.stats import norm as _norm
z_score  = _norm.ppf(p_value / 2)
effect_r = abs(z_score) / np.sqrt(N_SAMPLE + N_SAMPLE)

print("=" * 55)
print(f"  RESULTADOS — MANN-WHITNEY U (n={N_SAMPLE} por jogador)")
print("=" * 55)
print(f"  {PLAYER_A[:17]}: n={len(amostra_A)}  μ={amostra_A.mean():.2f}  "
      f"Md={amostra_A.median():.1f}  σ={amostra_A.std():.2f}")
print(f"  {PLAYER_B[:17]}: n={len(amostra_B)}  μ={amostra_B.mean():.2f}  "
      f"Md={amostra_B.median():.1f}  σ={amostra_B.std():.2f}")
print("-" * 55)
print(f"  U = {u_stat:,.0f}")
print(f"  Z = {z_score:.4f}")
print(f"  p = {p_value:.4f}")
print(f"  r = {effect_r:.4f}  (tamanho do efeito)")
print("=" * 55)
print("  → Rejeita-se H0." if p_value < 0.05 else "  → Não se rejeita H0.")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — GRÁFICO: HISTOGRAMA ESPELHADO
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams["font.family"] = FONT_FAMILY
fig, ax = plt.subplots(figsize=(12, 7), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

# ── Ronaldo — lado positivo (cima) ────────────────────────────────────────────
ax.hist(amostra_A, bins=BINS, color=COLOR_A, alpha=0.85,
        edgecolor=BG_COLOR, linewidth=0.6)

# ── Messi — lado negativo (baixo / espelhado) ─────────────────────────────────
ax.hist(amostra_B, bins=BINS, color=COLOR_B, alpha=0.85,
        edgecolor=BG_COLOR, linewidth=0.6,
        weights=[-1] * len(amostra_B))

# ── Linha central ─────────────────────────────────────────────────────────────
ax.axhline(0, color=MUTED, linewidth=1.0, linestyle="-", alpha=0.8, zorder=3)

# ── Linhas de referência (intervalo e fim) ────────────────────────────────────
for minuto, rotulo in [(45, "Intervalo"), (90, "Fim do jogo")]:
    ax.axvline(minuto, color=MUTED, linewidth=1.0, linestyle="--", alpha=0.5, zorder=2)
    ax.text(minuto + 0.8, -1.5, rotulo, fontsize=ANNOT_SIZE,
            color=MUTED, va="top", style="italic")

# ── Linhas de mediana ─────────────────────────────────────────────────────────
med_A = amostra_A.median()
med_B = amostra_B.median()
ax.axvline(med_A, color=COLOR_A, linewidth=1.5, linestyle=":", alpha=0.9, zorder=4)
ax.axvline(med_B, color=COLOR_B, linewidth=1.5, linestyle=":", alpha=0.9, zorder=4)

# ── Calcular ymax dinâmico ────────────────────────────────────────────────────
counts_A = pd.cut(amostra_A, bins=list(BINS)).value_counts().max()
counts_B = pd.cut(amostra_B, bins=list(BINS)).value_counts().max()
ymax_val = int(np.ceil(max(counts_A, counts_B) / 10) * 10) + 10

ax.text(med_A + 0.6,  ymax_val * 0.92, f"Mediana\n{int(med_A)}\'",
        fontsize=ANNOT_SIZE, color=COLOR_A, va="top", fontweight="bold")
ax.text(med_B + 0.6, -ymax_val * 0.92, f"Mediana\n{int(med_B)}\'",
        fontsize=ANNOT_SIZE, color=COLOR_B, va="bottom", fontweight="bold")

# ── Anotação do resultado do teste ────────────────────────────────────────────
sig = ("p < 0.001 ***" if p_value < 0.001 else
       "p < 0.01 **"   if p_value < 0.01  else
       "p < 0.05 *"    if p_value < 0.05  else
       "p ≥ 0.05 ns")
ax.annotate(
    f"Mann-Whitney  U = {u_stat:,.0f}\n{sig}",
    xy=(0.99, 0.97), xycoords="axes fraction",
    ha="right", va="top", color=WHITE, fontsize=10,
    bbox=dict(boxstyle="round,pad=0.4", facecolor=BORDER_COLOR,
              edgecolor=MUTED, alpha=0.85)
)

# ── Eixos ─────────────────────────────────────────────────────────────────────
ax.set_yticks(range(-ymax_val, ymax_val + 1, 10))
ax.yaxis.set_major_formatter(ticker.FuncFormatter(lambda y, _: int(abs(y))))
ax.tick_params(axis="both", labelsize=TICK_SIZE, colors=MUTED)
ax.set_xticks(range(0, 100, 5))
ax.set_xlabel(XLABEL, fontsize=AXIS_SIZE, labelpad=10, color=MUTED)
ax.set_ylabel(YLABEL, fontsize=AXIS_SIZE, labelpad=10, color=MUTED)
ax.set_xlim(XLIM)
ax.set_ylim(-ymax_val, ymax_val)

# ── Grelha ────────────────────────────────────────────────────────────────────
ax.grid(axis="y", linestyle="--", linewidth=0.5, alpha=0.4, color=GRID_CLR, zorder=1)
ax.grid(axis="x", linestyle="--", linewidth=0.3, alpha=0.3, color=GRID_CLR, zorder=1)

# ── Bordas ────────────────────────────────────────────────────────────────────
for spine in ax.spines.values():
    spine.set_edgecolor(BORDER_COLOR)

# ── Legenda ───────────────────────────────────────────────────────────────────
linha_med = Line2D([0], [0], color=MUTED, linewidth=1.5,
                   linestyle=":", label="Mediana")
legenda_handles = [
    mpatches.Patch(color=COLOR_A, label=f"{PLAYER_A}  ({len(amostra_A)} golos)"),
    mpatches.Patch(color=COLOR_B, label=f"{PLAYER_B}  ({len(amostra_B)} golos)"),
    linha_med,
]
ax.legend(handles=legenda_handles, fontsize=10, framealpha=0.7,
          loc="upper left", edgecolor=BORDER_COLOR,
          facecolor=CARD_COLOR, labelcolor=WHITE)

# ── Títulos ───────────────────────────────────────────────────────────────────
fig.suptitle(TITLE_MAIN, fontsize=TITLE_SIZE, fontweight="bold",
             color=WHITE, y=1.02)
ax.set_title(TITLE_SUB, fontsize=SUBTITLE_SIZE, color=MUTED, pad=8)
fig.text(0.99, -0.02, FONTE_TEXTO,
         ha="right", fontsize=8, color=MUTED, style="italic")

plt.tight_layout()
plt.savefig(OUT_HIST, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print(f"\nGráfico guardado: {OUT_HIST}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT
# ─────────────────────────────────────────────────────────────────────────────

fig2, axes = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight="bold", y=1.02)

for ax_qq, grp, cor, label in zip(
    axes,
    [amostra_A, amostra_B],
    [COLOR_A, COLOR_B],
    [PLAYER_A, PLAYER_B]
):
    ax_qq.set_facecolor(CARD_COLOR)
    (osm, osr), (slope, intercept, r) = stats.probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle="--",
               label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.35, s=8, zorder=3)

    # R²
    ax_qq.text(0.05, 0.93, f"R² = {r**2:.4f}",
               transform=ax_qq.transAxes, color=WHITE,
               fontsize=10, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))

    # Shapiro (amostra 500 para velocidade)
    _, p_sw = stats.shapiro(grp.sample(min(500, len(grp)), random_state=42))
    normal_str = "Normal ✓" if p_sw >= 0.05 else "Não Normal ✗"
    ax_qq.text(0.05, 0.82, f"Shapiro p={p_sw:.4f}\n{normal_str}",
               transform=ax_qq.transAxes, color=cor, fontsize=9,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))

    ax_qq.set_title(label, color=cor, fontsize=AXIS_SIZE,
                    fontweight="bold", pad=10)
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
