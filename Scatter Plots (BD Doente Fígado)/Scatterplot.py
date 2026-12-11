# =============================================================================
#  LIVER DATASET — Idade vs. Aspartato Aminotransferase (AST)
#  Pré-processamento: Remoção de outliers (IQR) + Transformação log(AST)
#  Teste Estatístico: Correlação de Pearson
#  Gráfico: Scatter Plot com linha de tendência
#  Autor: Melvin Pires
# =============================================================================
#
#  PERSONALIZAÇÃO RÁPIDA:
#  Todas as variáveis de estilo estão na secção "CONFIGURAÇÃO" abaixo.
#  Muda cores, fontes, títulos e caminhos sem tocar no código de análise.
#
#  NOTA METODOLÓGICA:
#  Os dados originais de AST não são normais (Shapiro p≈0).
#  Para aplicar Pearson foi necessário:
#    1. Remover outliers extremos via critério IQR (AST > Q3 + 1.5×IQR = 180 U/L)
#    2. Aplicar transformação log(AST) → Shapiro p=0.18 ✅
#    3. Amostragem estratificada por faixa etária (n=7 por faixa de 10 anos)
#  O eixo Y do gráfico exibe os valores originais de AST para legibilidade,
#  mas o teste estatístico é calculado sobre log(AST).
#
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.ticker import FuncFormatter
from scipy import stats

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "liver_patient_dataset.csv"
COL_AGE       = "Age"
COL_AST       = "Aspartate_Aminotransferase"
COLUNAS       = [
    "Age", "Gender", "Total_Bilirubin", "Direct_Bilirubin",
    "Alkaline_Phosphotase", "Alamine_Aminotransferase",
    "Aspartate_Aminotransferase", "Total_Protiens",
    "Albumin", "Albumin_Globulin_Ratio", "Dataset"
]

# ── Amostragem estratificada ──────────────────────────────────────────────────
N_AMOSTRAS    = 7       # amostras por faixa etária
PASSO         = 10      # largura da faixa etária em anos
RANDOM_STATE  = 42

# ── Remoção de outliers ───────────────────────────────────────────────────────
IQR_MULT      = 1.5     # multiplicador IQR para definir limite superior

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_MAIN    = "Relação entre Idade e Aspartato Aminotransferase (AST)"
TITLE_SUB     = (f"Amostragem Estratificada por Faixa Etária  "
                 f"({N_AMOSTRAS} amostras / {PASSO} anos)  |  "
                 f"Outliers removidos (IQR)  |  Teste: Pearson em log(AST)")
TITLE_QQ      = "QQ Plot — Teste de Normalidade após Pré-processamento"
XLABEL        = "Idade (anos)"
YLABEL        = "Aspartato Aminotransferase — AST (U/L)"
YLABEL_LOG    = "log(AST)"

# ── Paleta de cores (fundo escuro) ────────────────────────────────────────────
BG_COLOR      = "#0d1117"
CARD_COLOR    = "#161b22"
BORDER_COLOR  = "#30363d"
WHITE         = "#e6edf3"
MUTED         = "#8b949e"
C_SCATTER     = "#58a6ff"    # pontos scatter
C_TREND       = "#f78166"    # linha de tendência
C_BAND        = "#f78166"    # banda ±1 DP
C_DIAMOND     = "#d29922"    # diamantes de média
C_DIAMOND_EDG = "#e6edf3"    # bordo dos diamantes

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY   = "DejaVu Sans"
TITLE_SIZE    = 13
AXIS_SIZE     = 12
TICK_SIZE     = 10
ANNOT_SIZE    = 8

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI           = 180
OUT_SCATTER   = "scatter_liver_dark.png"
OUT_QQ        = "qqplot_liver.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO E PRÉ-PROCESSAMENTO
# ─────────────────────────────────────────────────────────────────────────────

df = pd.read_csv(CSV_PATH)
if len(df.columns) == len(COLUNAS):
    df.columns = COLUNAS

df = df.dropna(subset=[COL_AGE, COL_AST])
df[COL_AGE] = df[COL_AGE].astype(int)
n_original = len(df)

# ── Remoção de outliers via IQR ───────────────────────────────────────────────
Q1    = df[COL_AST].quantile(0.25)
Q3    = df[COL_AST].quantile(0.75)
IQR   = Q3 - Q1
UPPER = Q3 + IQR_MULT * IQR
df_clean   = df[df[COL_AST] <= UPPER].copy()
n_removed  = n_original - len(df_clean)

# ── Amostragem estratificada ──────────────────────────────────────────────────
idade_min = (df_clean[COL_AGE].min() // PASSO) * PASSO
bins      = list(range(idade_min,
                       int(df_clean[COL_AGE].max()) + PASSO + 1, PASSO))
labels    = [f"{b}-{b+PASSO-1}" for b in bins[:-1]]

df_clean["Faixa_Etaria"] = pd.cut(
    df_clean[COL_AGE], bins=bins, right=False, labels=labels
)

np.random.seed(RANDOM_STATE)
estratos = []
for faixa, grupo in df_clean.groupby("Faixa_Etaria", observed=True):
    n = min(N_AMOSTRAS, len(grupo))
    if n > 0:
        estratos.append(grupo.sample(n=n, random_state=RANDOM_STATE))

df_s = pd.concat(estratos).reset_index(drop=True)

# ── Transformação log(AST) ────────────────────────────────────────────────────
df_s["AST_log"] = np.log(df_s[COL_AST])

x      = df_s[COL_AGE].values
y_raw  = df_s[COL_AST].values       # valores originais para o gráfico
y_log  = df_s["AST_log"].values     # valores transformados para o teste

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# ── Normalidade após pré-processamento ───────────────────────────────────────
_, p_sw_age = stats.shapiro(x)
_, p_sw_ast = stats.shapiro(y_log)

# ── Correlação de Pearson (sobre log(AST)) ────────────────────────────────────
#    Escolhido porque:
#      • Após remoção de outliers IQR e transformação log, ambas as variáveis
#        são normais (Shapiro p>0.05)
#      • Objetivo: verificar correlação linear entre duas variáveis contínuas
#      • Pearson mede a força e direção da relação linear: -1 ≤ r ≤ 1
#    Fórmula: r = Σ[(xᵢ-x̄)(yᵢ-ȳ)] / √[Σ(xᵢ-x̄)² × Σ(yᵢ-ȳ)²]
r_pearson, p_pearson = stats.pearsonr(x, y_log)

# ── Regressão linear (sobre log(AST) para tendência) ─────────────────────────
slope, intercept, _, _, _ = stats.linregress(x, y_log)

# ── Para exibição no gráfico: reverter tendência para escala original ─────────
x_lin    = np.linspace(x.min(), x.max(), 300)
y_trend  = np.exp(slope * x_lin + intercept)   # e^(log tendência) = escala original

# Banda ±1 DP dos resíduos em log, revertida
std_res   = (y_log - (slope * x + intercept)).std()
y_upper   = np.exp(slope * x_lin + intercept + std_res)
y_lower   = np.exp(slope * x_lin + intercept - std_res)

print("=" * 60)
print("  RESULTADOS — CORRELAÇÃO DE PEARSON")
print("=" * 60)
print(f"  Registos originais  : {n_original}")
print(f"  Removidos (IQR>180) : {n_removed}")
print(f"  Amostra estratif.   : {len(df_s)}")
print("-" * 60)
print(f"  Shapiro Age         : p = {p_sw_age:.4f} {'✅' if p_sw_age>=0.05 else '❌'}")
print(f"  Shapiro log(AST)    : p = {p_sw_ast:.4f} {'✅' if p_sw_ast>=0.05 else '❌'}")
print("-" * 60)
print(f"  r  = {r_pearson:.4f}")
print(f"  p  = {p_pearson:.4f}")
print(f"  r² = {r_pearson**2:.4f}  (variância explicada)")
print("=" * 60)
print(f"  → {'Rejeita H0.' if p_pearson < 0.05 else 'Não rejeita H0.'}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — SCATTER PLOT
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams["font.family"] = FONT_FAMILY

fig, ax = plt.subplots(figsize=(11, 7), facecolor=BG_COLOR)
ax.set_facecolor(CARD_COLOR)

# ── Banda ±1 DP (escala original) ─────────────────────────────────────────────
ax.fill_between(x_lin, y_lower, y_upper,
                color=C_BAND, alpha=0.12, label="Banda ±1 DP", zorder=2)

# ── Linha de tendência (escala original) ──────────────────────────────────────
ax.plot(x_lin, y_trend, color=C_TREND, lw=2.2, ls="--",
        label=f"Tendência  (r = {r_pearson:.2f},  p = {p_pearson:.3f})",
        zorder=4)

# ── Scatter ───────────────────────────────────────────────────────────────────
ax.scatter(x, y_raw, color=C_SCATTER, alpha=0.80,
           edgecolors=BG_COLOR, linewidths=0.7,
           s=90, zorder=3, label=f"Pacientes (n={len(df_s)})")

# ── Diamantes com média por faixa etária ──────────────────────────────────────
medias        = df_s.groupby("Faixa_Etaria", observed=True)[COL_AST].mean()
faixas_centro = [(bins[i] + bins[i+1]) / 2 for i in range(len(bins)-1)]

for fc, (faixa, media) in zip(faixas_centro, medias.items()):
    ax.scatter(fc, media, marker="D", s=120,
               color=C_DIAMOND, edgecolors=C_DIAMOND_EDG,
               linewidths=0.8, zorder=5)
    ax.annotate(f"μ={media:.0f}",
                xy=(fc, media), xytext=(5, 6),
                textcoords="offset points",
                fontsize=ANNOT_SIZE, color=WHITE)

# ── Anotação do teste ─────────────────────────────────────────────────────────
sig = ("p < 0.001 ***" if p_pearson < 0.001 else
       "p < 0.01 **"   if p_pearson < 0.01  else
       "p < 0.05 *"    if p_pearson < 0.05  else
       "p ≥ 0.05 ns")
ax.annotate(
    f"Pearson  r = {r_pearson:.3f}\n{sig}\nlog(AST) normalizado",
    xy=(0.02, 0.97), xycoords="axes fraction",
    ha="left", va="top", color=WHITE, fontsize=9,
    bbox=dict(boxstyle="round,pad=0.4", facecolor=BORDER_COLOR,
              edgecolor=MUTED, alpha=0.88)
)

# ── Estilos ───────────────────────────────────────────────────────────────────
ax.set_xlabel(XLABEL, fontsize=AXIS_SIZE, color=MUTED, labelpad=8)
ax.set_ylabel(YLABEL, fontsize=AXIS_SIZE, color=MUTED, labelpad=8)
ax.set_title(f"{TITLE_MAIN}\n{TITLE_SUB}",
             fontsize=TITLE_SIZE, fontweight="bold", color=WHITE, pad=12)
ax.tick_params(colors=MUTED, labelsize=TICK_SIZE)
ax.grid(True, ls="--", alpha=0.25, color=BORDER_COLOR, zorder=1)
ax.set_axisbelow(True)
for sp in ax.spines.values():
    sp.set_edgecolor(BORDER_COLOR)

# ── Legenda ───────────────────────────────────────────────────────────────────
handle_diamond = Line2D([0], [0], marker="D", color="w",
                        markerfacecolor=C_DIAMOND,
                        markeredgecolor=C_DIAMOND_EDG,
                        markersize=9, label="Média por faixa etária")
handles, labels_leg = ax.get_legend_handles_labels()
ax.legend(handles=handles + [handle_diamond],
          fontsize=9.5, loc="upper right",
          framealpha=0.7, facecolor=CARD_COLOR,
          edgecolor=BORDER_COLOR, labelcolor=WHITE)

plt.tight_layout()
plt.savefig(OUT_SCATTER, dpi=DPI, bbox_inches="tight", facecolor=BG_COLOR)
plt.show()
print(f"\nGráfico guardado: {OUT_SCATTER}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT (Age e log(AST))
# ─────────────────────────────────────────────────────────────────────────────

fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight="bold", y=1.02)

for ax_qq, grp, cor, label, p_sw in zip(
    axes2,
    [x, y_log],
    [C_SCATTER, C_TREND],
    [COL_AGE, "log(AST)"],
    [p_sw_age, p_sw_ast]
):
    ax_qq.set_facecolor(CARD_COLOR)
    (osm, osr), (slope_q, intercept_q, r_q) = stats.probplot(grp, dist="norm")
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope_q * x_line + intercept_q,
               color=WHITE, linewidth=1.6, linestyle="--",
               label="Normal teórica", zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.5, s=30, zorder=3)

    ax_qq.text(0.05, 0.93, f"R² = {r_q**2:.4f}",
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