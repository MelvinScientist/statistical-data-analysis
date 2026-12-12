# =============================================================================
#  RONALDO vs MESSI — Densidade de Golos por Minuto (KDE Espelhado)
#  Teste Estatístico: Mann-Whitney U (não paramétrico)
#  Gráfico: Curva de Densidade KDE Espelhada
#   Autor: Melvin Pires
# =============================================================================
#
#  PERSONALIZAÇÃO RÁPIDA:
#  Todas as variáveis de estilo estão na secção "CONFIGURAÇÃO" abaixo.
#  Muda cores, fontes, títulos e caminhos sem tocar no código de análise.
#
#  DIFERENÇA vs PROJETO ANTERIOR (histograma):
#  Este gráfico usa estimativa por kernel gaussiano (KDE) em vez de barras,
#  produzindo uma curva suave e contínua da distribuição dos golos por minuto.
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import matplotlib.ticker as ticker
from matplotlib.lines import Line2D
from scipy.stats import mannwhitneyu, gaussian_kde, norm as sp_norm, shapiro

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "data.csv"
COL_PLAYER    = "Player"
COL_MINUTE    = "Minute"
PLAYER_A      = "Cristiano Ronaldo"
PLAYER_B      = "Lionel Messi"

# ── KDE ───────────────────────────────────────────────────────────────────────
KDE_BW        = 0.18        # bandwidth do kernel gaussiano
X_POINTS      = 500         # resolução da curva
X_MIN         = 0
X_MAX         = 97

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_MAIN    = "A que horas marcam? — Densidade de Golos por Minuto"
TITLE_SUB     = "Ronaldo (cima) vs Messi (baixo)  |  KDE com bandwidth = 0.18"
TITLE_QQ      = "QQ Plot — Teste de Normalidade (universo completo)"
FONTE_TEXTO   = "Fonte: data.csv  |  Estimativa por kernel gaussiano (KDE)"

# ── Paleta de cores (fundo escuro) ────────────────────────────────────────────
BG_COLOR      = "#0d1117"
CARD_COLOR    = "#161b22"
BORDER_COLOR  = "#30363d"
WHITE         = "#e6edf3"
MUTED         = "#8b949e"
COLOR_A       = "#58a6ff"    # Ronaldo — azul
COLOR_B       = "#f78166"    # Messi   — salmão
GRID_CLR      = "#30363d"

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY   = "DejaVu Sans"
TITLE_SIZE    = 15
SUBTITLE_SIZE = 10
AXIS_SIZE     = 12
TICK_SIZE     = 10
ANNOT_SIZE    = 8

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI           = 180
OUT_KDE       = "kde_ronaldo_messi_dark.png"
OUT_QQ        = "qqplot_kde_ronaldo_messi.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO E PARSING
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

amostra_A = df[df[COL_PLAYER] == PLAYER_A]["Minuto"].dropna().values
amostra_B = df[df[COL_PLAYER] == PLAYER_B]["Minuto"].dropna().values

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — KDE
# ─────────────────────────────────────────────────────────────────────────────

x       = np.linspace(X_MIN, X_MAX, X_POINTS)
kde_a   = gaussian_kde(amostra_A, bw_method=KDE_BW)
kde_b   = gaussian_kde(amostra_B, bw_method=KDE_BW)
dens_a  =  kde_a(x)    # positivo — cima
dens_b  = -kde_b(x)    # negativo — espelhado

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Mann-Whitney U ─────────────────────────────────────────────────────────────
#    Escolhido porque:
#      • Distribuição dos minutos é aproximadamente uniforme (0-90 min)
#      • Nenhuma transformação (log, sqrt, Box-Cox, Yeo-Johnson) normaliza os dados
#      • Dois grupos independentes com tamanhos diferentes (710 vs 703)
#      • Rácio de desvios padrão ≈ 1.03 (muito abaixo de 2×)
#    Fórmula: U = n1·n2 + n1(n1+1)/2 − R1
u_stat, p_value = mannwhitneyu(amostra_A, amostra_B, alternative="two-sided")

z_score  = sp_norm.ppf(p_value / 2)
effect_r = abs(z_score) / np.sqrt(len(amostra_A) + len(amostra_B))

print("=" * 55)
print(f"  RESULTADOS — MANN-WHITNEY U")
print("=" * 55)
print(f"  {PLAYER_A}: n={len(amostra_A):>4}  Md={np.median(amostra_A):.1f} min  "
      f"μ={amostra_A.mean():.1f}  σ={amostra_A.std():.1f}")
print(f"  {PLAYER_B}: n={len(amostra_B):>4}  Md={np.median(amostra_B):.1f} min  "
      f"μ={amostra_B.mean():.1f}  σ={amostra_B.std():.1f}")
print("-" * 55)
print(f"  U = {u_stat:,.0f}")
print(f"  Z = {z_score:.4f}")
print(f"  p = {p_value:.4f}")
print(f"  r = {effect_r:.4f}  (tamanho do efeito)")
print("=" * 55)
print(f"  → {'Rejeita-se H0.' if p_value < 0.05 else 'Não se rejeita H0.'}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — GRÁFICO KDE ESPELHADO
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams["font.family"] = FONT_FAMILY

fig, ax = plt.subplots(figsize=(12, 7), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

# ── Áreas preenchidas ─────────────────────────────────────────────────────────
ax.fill_between(x, dens_a, 0, color=COLOR_A, alpha=0.40, zorder=2)
ax.fill_between(x, dens_b, 0, color=COLOR_B, alpha=0.40, zorder=2)

# ── Linhas de contorno ────────────────────────────────────────────────────────
ax.plot(x, dens_a, color=COLOR_A, linewidth=2.2, zorder=3)
ax.plot(x, dens_b, color=COLOR_B, linewidth=2.2, zorder=3)

# ── Linha central ─────────────────────────────────────────────────────────────
ax.axhline(0, color=MUTED, linewidth=1.0, linestyle="-", alpha=0.8, zorder=4)

# ── Linhas de referência (intervalo e fim) ────────────────────────────────────
ymax_val = dens_a.max()
for minuto, rotulo in [(45, "Intervalo"), (90, "Fim do jogo")]:
    ax.axvline(minuto, color=MUTED, linewidth=1.0,
               linestyle="--", alpha=0.5, zorder=2)
    ax.text(minuto + 0.8, -ymax_val * 0.06,
            rotulo, fontsize=ANNOT_SIZE, color=MUTED,
            va="top", style="italic")

# ── Medianas ──────────────────────────────────────────────────────────────────
med_a = np.median(amostra_A)
med_b = np.median(amostra_B)
ax.axvline(med_a, color=COLOR_A, linewidth=1.5,
           linestyle=":", alpha=0.9, zorder=5)
ax.axvline(med_b, color=COLOR_B, linewidth=1.5,
           linestyle=":", alpha=0.9, zorder=5)
ax.text(med_a + 0.6,  ymax_val * 0.88,
        f"Mediana\n{int(med_a)}'",
        fontsize=ANNOT_SIZE, color=COLOR_A, va="top", fontweight="bold")
ax.text(med_b + 0.6, -ymax_val * 0.88,
        f"Mediana\n{int(med_b)}'",
        fontsize=ANNOT_SIZE, color=COLOR_B, va="bottom", fontweight="bold")

# ── Anotação do teste ─────────────────────────────────────────────────────────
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
ax.yaxis.set_major_formatter(
    ticker.FuncFormatter(lambda y, _: f"{abs(y):.3f}")
)
ax.tick_params(axis="both", labelsize=TICK_SIZE, colors=MUTED)
ax.set_xticks(range(0, 100, 5))
ax.set_xlabel("Minuto do Jogo", fontsize=AXIS_SIZE, labelpad=10, color=MUTED)
ax.set_ylabel("Densidade", fontsize=AXIS_SIZE, labelpad=10, color=MUTED)
ax.set_xlim(X_MIN, X_MAX)
ypad = ymax_val * 0.20
ax.set_ylim(-ymax_val - ypad, ymax_val + ypad)

# ── Grelha ────────────────────────────────────────────────────────────────────
ax.grid(axis="y", linestyle="--", linewidth=0.5,
        alpha=0.4, color=GRID_CLR, zorder=1)
ax.grid(axis="x", linestyle="--", linewidth=0.3,
        alpha=0.3, color=GRID_CLR, zorder=1)

# ── Bordas ────────────────────────────────────────────────────────────────────
for sp in ax.spines.values():
    sp.set_edgecolor(BORDER_COLOR)

# ── Legenda ───────────────────────────────────────────────────────────────────
linha_med = Line2D([0], [0], color=MUTED, linewidth=1.5,
                   linestyle=":", label="Mediana")
legenda_handles = [
    mpatches.Patch(color=COLOR_A, alpha=0.7,
                   label=f"{PLAYER_A}  ({len(amostra_A)} golos)"),
    mpatches.Patch(color=COLOR_B, alpha=0.7,
                   label=f"{PLAYER_B}  ({len(amostra_B)} golos)"),
    linha_med,
]
ax.legend(handles=legenda_handles, fontsize=10, framealpha=0.7,
          loc="upper left", edgecolor=BORDER_COLOR,
          facecolor=CARD_COLOR, labelcolor=WHITE)

# ── Títulos ───────────────────────────────────────────────────────────────────
fig.suptitle(TITLE_MAIN, fontsize=TITLE_SIZE,
             fontweight="bold", color=WHITE, y=1.02)
ax.set_title(TITLE_SUB, fontsize=SUBTITLE_SIZE, color=MUTED, pad=8)
fig.text(0.99, -0.02, FONTE_TEXTO,
         ha="right", fontsize=8, color=MUTED, style="italic")

plt.tight_layout()
plt.savefig(OUT_KDE, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print(f"\nGráfico guardado: {OUT_KDE}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 6 — QQ PLOT
# ─────────────────────────────────────────────────────────────────────────────

from scipy.stats import probplot

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight="bold", y=1.02)

for ax_qq, grp, cor, label in zip(
    axes2,
    [amostra_A, amostra_B],
    [COLOR_A, COLOR_B],
    [PLAYER_A, PLAYER_B]
):
    ax_qq.set_facecolor(CARD_COLOR)
    (osm, osr), (slope, intercept, r) = probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle="--",
               label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.35, s=8, zorder=3)

    ax_qq.text(0.05, 0.93, f"R² = {r**2:.4f}",
               transform=ax_qq.transAxes, color=WHITE,
               fontsize=10, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))
    _, p_sw = shapiro(pd.Series(grp).sample(min(500, len(grp)), random_state=42))
    normal_str = "Normal ✓" if p_sw >= 0.05 else "Não Normal ✗"
    ax_qq.text(0.05, 0.81, f"Shapiro p={p_sw:.4f}\n{normal_str}",
               transform=ax_qq.transAxes, color=cor, fontsize=9,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))

    ax_qq.set_title(label, color=cor, fontsize=12,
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
