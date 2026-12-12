# =============================================================================
#  BASILEIA — Distribuição de Temperatura Horária por Mês
#  Teste Estatístico: Kruskal-Wallis + Dunn Post-hoc (Bonferroni)
#  Gráfico: Ridgeline Plot
#  Autor: Melvin Pires
# =============================================================================
#
#  PERSONALIZAÇÃO RÁPIDA:
#  Todas as variáveis de estilo estão na secção "CONFIGURAÇÃO" abaixo.
#  Muda cores, fontes, títulos e caminhos sem tocar no código de análise.
#
#  NOTA: Com n=30 e random_state=1, os dados normalizam (Shapiro p>0.05 em
#  todos os meses) — seria possível usar ANOVA. Optou-se por Kruskal-Wallis
#  sobre o universo completo para maior representatividade.
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.ticker as ticker
from matplotlib.gridspec import GridSpec
from scipy.stats import kruskal, rankdata, gaussian_kde, shapiro
from scipy.stats import norm as sp_norm
from itertools import combinations

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "dataexport_20260519T225506.csv"
SKIP_ROWS     = 9           # linhas de cabeçalho a ignorar
COL_TIMESTAMP = "timestamp"
COL_TEMP      = "temperature"
TS_FORMAT     = "%Y%m%dT%H%M"
MAX_MONTH     = 4           # incluir meses 1 até este

# ── Meses ─────────────────────────────────────────────────────────────────────
MESES     = [1, 2, 3, 4]
MESES_PT  = ["Janeiro", "Fevereiro", "Março", "Abril"]

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_MAIN  = "Distribuição de Temperatura Horária por Mês"
TITLE_SUB   = "Basileia, Suíça  ·  Janeiro–Abril 2026  ·  Dados horários  ·  2 m altitude"
TITLE_QQ    = "QQ Plot — Teste de Normalidade por Mês"
XLABEL      = "Temperatura (°C)"

# ── Paleta de cores ───────────────────────────────────────────────────────────
BG_COLOR    = "#0d1117"
CARD_COLOR  = "#161b22"
BORDER_COLOR= "#30363d"
WHITE       = "#e6edf3"
MUTED       = "#8b949e"
ZERO_COLOR  = "#f85149"   # linha dos 0°C

# Cores por mês (do mais frio ao mais quente)
MONTH_COLORS = {
    1: "#58a6ff",   # Janeiro  — azul frio
    2: "#a371f7",   # Fevereiro — lilás
    3: "#f6c90e",   # Março    — amarelo
    4: "#3fb950",   # Abril    — verde
}

# ── Parâmetros do ridgeline ───────────────────────────────────────────────────
OVERLAP     = 2.6       # sobreposição entre curvas
KDE_BW      = 0.15      # largura de banda do KDE
X_POINTS    = 600       # resolução da curva KDE
REF_LINES   = [-5, 0, 5, 10, 15, 20]   # linhas verticais de referência

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY  = "DejaVu Sans"
TITLE_SIZE   = 16
SUBTITLE_SIZE= 10
LABEL_SIZE   = 13
STATS_SIZE   = 8
MEDIAN_SIZE  = 8.5
ANNOT_SIZE   = 9.5

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI          = 180
OUT_RIDGE    = "ridgeline_temperatura_basileia_dark.png"
OUT_QQ       = "qqplot_temperatura_basileia.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO E PREPARAÇÃO
# ─────────────────────────────────────────────────────────────────────────────

df_raw = pd.read_csv(CSV_PATH)
data   = df_raw.iloc[SKIP_ROWS:].copy()
data.columns = [COL_TIMESTAMP, COL_TEMP]
data[COL_TIMESTAMP] = pd.to_datetime(data[COL_TIMESTAMP], format=TS_FORMAT)
data[COL_TEMP]      = pd.to_numeric(data[COL_TEMP], errors="coerce")
data = data.dropna()
data = data[data[COL_TIMESTAMP].dt.month <= MAX_MONTH].copy()
data["month"] = data[COL_TIMESTAMP].dt.month

grupos = {m: data[data["month"] == m][COL_TEMP].values for m in MESES}

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Kruskal-Wallis ─────────────────────────────────────────────────────────────
#    Escolhido porque:
#      • Dados horários com distribuição bimodal (pico diurno e noturno)
#      • Nenhuma transformação (log, sqrt, Box-Cox, Yeo-Johnson) normaliza todos
#      • 4 grupos independentes (meses) com amostras de tamanhos diferentes
#      • Rácio máximo de desvios padrão ≈ 1,50 (abaixo de 2×)
#    NOTA: Com n=30 e random_state=1 seria possível usar ANOVA (Shapiro p>0,05)
#    Fórmula: H = [12 / N(N+1)] × Σ(Rᵢ² / nᵢ) − 3(N+1)
kw_h, kw_p = kruskal(*[grupos[m] for m in MESES])

# ── Tamanho do efeito η² ──────────────────────────────────────────────────────
N_total = sum(len(grupos[m]) for m in MESES)
eta2    = (kw_h - len(MESES) + 1) / (N_total - len(MESES))

# ── Post-hoc: Dunn com Bonferroni ─────────────────────────────────────────────
def dunn_bonferroni(groups, labels):
    all_vals   = np.concatenate(groups)
    ranks      = rankdata(all_vals)
    n_total    = len(all_vals)
    sizes, rank_means = [], []
    idx = 0
    for g in groups:
        sizes.append(len(g))
        rank_means.append(ranks[idx:idx+len(g)].mean())
        idx += len(g)
    n_comp = len(list(combinations(range(len(groups)), 2)))
    result = {}
    for i, j in combinations(range(len(groups)), 2):
        z = abs(rank_means[i] - rank_means[j]) / np.sqrt(
            (n_total*(n_total+1)/12) * (1/sizes[i] + 1/sizes[j]))
        p_bonf = min(2 * sp_norm.sf(z) * n_comp, 1.0)
        result[(labels[i], labels[j])] = round(p_bonf, 6)
    return result

dunn    = dunn_bonferroni([grupos[m] for m in MESES], MESES_PT)
rejeita = kw_p < 0.05
decisao = "Rejeita H₀  ✓" if rejeita else "Não rejeita H₀  ✗"
cor_dec = "#3fb950" if rejeita else "#f85149"

print("=" * 60)
print("  RESULTADOS — KRUSKAL-WALLIS")
print("=" * 60)
for m, nome in zip(MESES, MESES_PT):
    g = grupos[m]
    print(f"  {nome:12}: n={len(g):4}  μ={g.mean():.2f}°C  "
          f"Md={np.median(g):.2f}°C  σ={g.std():.2f}")
print("-" * 60)
print(f"  H  = {kw_h:.4f}")
print(f"  p  = {kw_p:.2e}")
print(f"  η² = {eta2:.4f}  (tamanho do efeito)")
print(f"  → {decisao}")
print()
print("  POST-HOC — DUNN (Bonferroni)")
print("-" * 60)
alpha_bonf = 0.05 / len(dunn)
for par, p in dunn.items():
    sig = "***" if p<0.001 else ("**" if p<0.01 else ("*" if p<0.05 else "ns"))
    print(f"  {par[0]:12} vs {par[1]:12}: p={p:.6f}  {sig}")
print("=" * 60)

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — RIDGELINE PLOT
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams["font.family"] = FONT_FAMILY

N       = len(MESES)
T_MIN   = data[COL_TEMP].min() - 1
T_MAX   = data[COL_TEMP].max() + 1
X_GRID  = np.linspace(T_MIN, T_MAX, X_POINTS)

fig, axes = plt.subplots(N, 1, figsize=(13, 9), facecolor=BG_COLOR)
fig.subplots_adjust(hspace=-0.48)

for i, (mes, mes_pt) in enumerate(zip(reversed(MESES), reversed(MESES_PT))):
    ax  = axes[i]
    cor = MONTH_COLORS[mes]
    vals = grupos[mes]

    # KDE
    kde  = gaussian_kde(vals, bw_method=KDE_BW)
    dens = kde(X_GRID)
    dens = dens / dens.max() * OVERLAP

    ax.set_facecolor("none")
    ax.patch.set_alpha(0)

    # ── Preenchimento + linha ─────────────────────────────────────────────────
    ax.fill_between(X_GRID, dens, alpha=0.50, color=cor, zorder=N - i)
    ax.fill_between(X_GRID, dens, alpha=0.12, color="white", zorder=N - i)
    ax.plot(X_GRID, dens, color=cor, linewidth=2.0, zorder=N - i + 1)
    ax.axhline(0, color=BORDER_COLOR, linewidth=0.8, zorder=N - i)

    # ── Linhas de referência verticais ───────────────────────────────────────
    for ref in REF_LINES:
        ax.axvline(ref, color=BORDER_COLOR, linewidth=0.4,
                   linestyle="--", alpha=0.35, zorder=0)

    # ── Mediana ───────────────────────────────────────────────────────────────
    mediana = np.median(vals)
    dens_md = kde(mediana)[0] / kde(X_GRID).max() * OVERLAP
    ax.vlines(mediana, 0, dens_md, color=WHITE,
              linewidth=1.8, linestyle="--", zorder=N - i + 2, alpha=0.85)
    ax.text(mediana + 0.4, dens_md + 0.06,
            f"{mediana:.1f}°C", color=WHITE, fontsize=MEDIAN_SIZE,
            va="bottom", zorder=N - i + 2)

    # ── Rótulo mês + stats ────────────────────────────────────────────────────
    ax.text(T_MIN + 0.5, 0.12, mes_pt,
            color=cor, fontsize=LABEL_SIZE, fontweight="black",
            va="bottom", zorder=N - i + 2)
    ax.text(T_MIN + 0.5, -0.28,
            f"μ={vals.mean():.1f}°C   σ={vals.std():.1f}°C   n={len(vals):,}",
            color=MUTED, fontsize=STATS_SIZE, va="top", zorder=N - i + 2)

    ax.set_xlim(T_MIN, T_MAX)
    ax.set_ylim(-0.5, OVERLAP + 0.4)
    ax.set_yticks([])
    ax.spines[:].set_visible(False)

    if i == N - 1:
        ax.set_xlabel(XLABEL, color=MUTED, fontsize=11, labelpad=8)
        ax.tick_params(axis="x", colors=MUTED, labelsize=9)
        ax.spines["bottom"].set_visible(True)
        ax.spines["bottom"].set_color(BORDER_COLOR)
        ax.xaxis.set_major_locator(ticker.MultipleLocator(5))
    else:
        ax.set_xticks([])

# ── Linha 0°C destacada ───────────────────────────────────────────────────────
for ax in axes:
    ax.axvline(0, color=ZERO_COLOR, linewidth=0.8,
               linestyle="-", alpha=0.5, zorder=1)

# ── Títulos ───────────────────────────────────────────────────────────────────
fig.text(0.5, 0.97, TITLE_MAIN,
         ha="center", color=WHITE, fontsize=TITLE_SIZE, fontweight="black")
fig.text(0.5, 0.945, TITLE_SUB,
         ha="center", color=MUTED, fontsize=SUBTITLE_SIZE)
fig.text(0.91, 0.22, "─── 0°C", color=ZERO_COLOR,
         fontsize=8.5, ha="right", alpha=0.8)

# ── Anotação discreta do resultado Kruskal-Wallis (canto inferior direito) ────
#    H0/H1 são intencionalmente omitidos do gráfico — constam apenas no relatório
sig_kw = ("p < 0.001 ***" if kw_p < 0.001 else
          "p < 0.01 **"   if kw_p < 0.01  else
          "p ≥ 0.05 ns")
fig.text(0.93, 0.04,
         f"Kruskal-Wallis  H = {kw_h:.2f}  {sig_kw}",
         ha="right", color=MUTED, fontsize=8.5, style="italic")

plt.savefig(OUT_RIDGE, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print(f"\nGráfico guardado: {OUT_RIDGE}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT 2×2
# ─────────────────────────────────────────────────────────────────────────────

from scipy.stats import probplot

fig2, axes2 = plt.subplots(2, 2, figsize=(12, 10), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight="bold", y=1.01)

for ax_qq, mes, mes_pt in zip(axes2.flat, MESES, MESES_PT):
    grp = grupos[mes]
    cor = MONTH_COLORS[mes]
    ax_qq.set_facecolor(CARD_COLOR)

    (osm, osr), (slope, intercept, r) = probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle="--",
               label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.25, s=5, zorder=3)

    ax_qq.text(0.05, 0.93, f"R² = {r**2:.4f}",
               transform=ax_qq.transAxes, color=WHITE,
               fontsize=10, fontweight="bold",
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))
    _, p_sw = shapiro(pd.Series(grp).sample(min(300, len(grp)), random_state=42))
    normal_str = "Normal ✓" if p_sw >= 0.05 else "Não Normal ✗"
    ax_qq.text(0.05, 0.81, f"Shapiro p={p_sw:.4f}\n{normal_str}",
               transform=ax_qq.transAxes, color=cor, fontsize=9,
               bbox=dict(boxstyle="round,pad=0.3", facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))

    ax_qq.set_title(mes_pt, color=cor, fontsize=12,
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
