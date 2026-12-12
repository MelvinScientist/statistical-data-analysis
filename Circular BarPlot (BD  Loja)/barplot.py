# =============================================================================
#  SHOPPING TRENDS — Valor de Compra por Estação do Ano
#  Teste Estatístico: Kruskal-Wallis + Post-hoc Mann-Whitney (Bonferroni)
#  Gráfico: Gráfico Circular de Barras (Polar)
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
from scipy import stats
from itertools import combinations

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 1 — CONFIGURAÇÃO  (alterar aqui para personalizar)
# ─────────────────────────────────────────────────────────────────────────────

# ── Ficheiro e variáveis ──────────────────────────────────────────────────────
CSV_PATH      = "shopping_trends.csv"
COL_SEASON    = "Season"
COL_ITEM      = "Item Purchased"
COL_SIZE      = "Size"
COL_VALUE     = "Purchase Amount (USD)"
TOP_N_ITEMS   = 4          # número de itens mais populares a mostrar

# ── Mapeamento de estações (inglês → português) ───────────────────────────────
SEASON_MAP    = {
    'Winter': 'Inverno',
    'Spring': 'Primavera',
    'Summer': 'Verão',
    'Fall':   'Outono'
}
# Ordem das estações no gráfico
SEASON_ORDER  = ['Inverno', 'Primavera', 'Verão', 'Outono']

# ── Títulos ───────────────────────────────────────────────────────────────────
TITLE_POLAR   = "Tendências de Compras por Estação\n(Top 4 Itens e Tamanhos)"
TITLE_QQ      = "QQ Plot — Teste de Normalidade por Estação"

# ── Paleta de cores ───────────────────────────────────────────────────────────
BG_COLOR      = "#0d1117"    # fundo da figura
CARD_COLOR    = "#161b22"    # fundo do painel
BORDER_COLOR  = "#30363d"    # bordas e grelha
WHITE         = "#e6edf3"    # texto principal
MUTED         = "#8b949e"    # texto secundário
GROUP_COLORS  = ["#e6edf3", "#8b949e", "#58a6ff", "#f78166"]  # cor de cada estação no centro

# Cores dos 4 itens principais (ordem = top_items da análise)
ITEM_COLORS   = ["#58a6ff", "#f78166", "#3fb950", "#d29922"]

# ── Gráfico polar ─────────────────────────────────────────────────────────────
PAD           = 4            # espaço entre grupos (estações)
OFFSET        = np.pi / 2    # rotação inicial

# ── Tipografia ────────────────────────────────────────────────────────────────
FONT_FAMILY   = "DejaVu Sans"
TITLE_SIZE    = 18
LABEL_SIZE    = 9
GROUP_SIZE    = 13
ANNOT_SIZE    = 10

# ── Resolução e saída ─────────────────────────────────────────────────────────
DPI           = 180
OUT_POLAR     = "shopping_polar_dark.png"
OUT_QQ        = "qqplot_shopping.png"

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 2 — CARREGAMENTO E PREPARAÇÃO
# ─────────────────────────────────────────────────────────────────────────────

df_raw = pd.read_csv(CSV_PATH)
df_raw[COL_SEASON] = df_raw[COL_SEASON].map(SEASON_MAP)

# Top N itens mais populares
top_items = df_raw[COL_ITEM].value_counts().head(TOP_N_ITEMS).index.tolist()
df_top    = df_raw[df_raw[COL_ITEM].isin(top_items)].copy()

# Combinação Item + Tamanho (ex: "Pants (M)")
df_top['Item_Size'] = df_top[COL_ITEM] + " (" + df_top[COL_SIZE] + ")"

# Contagem por Estação × Item_Size
df_grouped = (
    df_top.groupby([COL_SEASON, 'Item_Size'])
    .size()
    .reset_index(name='value')
    .rename(columns={COL_SEASON: 'group', 'Item_Size': 'name'})
)

# Ordenar SEASON_ORDER e por valor decrescente dentro de cada estação
df_grouped['group'] = pd.Categorical(df_grouped['group'],
                                     categories=SEASON_ORDER, ordered=True)
df_sorted = df_grouped.sort_values(
    ['group', 'value'], ascending=[True, False]
).reset_index(drop=True)

VALUES = df_sorted['value'].values
LABELS = df_sorted['name'].values
GROUP  = df_sorted['group'].values

# Cores por item base
item_base  = [lbl.split(' (')[0] for lbl in LABELS]
brand_colors = dict(zip(top_items, ITEM_COLORS))
COLORS     = [brand_colors[n] for n in item_base]

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 3 — TESTES ESTATÍSTICOS
# ─────────────────────────────────────────────────────────────────────────────

# Grupos por estação (Purchase Amount)
season_groups = {
    s: df_raw[df_raw[COL_SEASON] == s][COL_VALUE].dropna()
    for s in SEASON_ORDER
}

# ── Kruskal-Wallis ─────────────────────────────────────────────────────────────
#    Escolhido porque:
#      • Dados não normais (Shapiro-Wilk p ≈ 0 em todos os grupos)
#      • Mais de 3 grupos independentes (4 estações)
#      • Amostras com tamanhos diferentes entre estações
#      • Rácio máximo dos desvios padrão ≈ 1,02 (muito abaixo de 2×)
#    Fórmula: H = [12 / N(N+1)] * Σ(Rᵢ² / nᵢ) - 3(N+1)
kw_stat, p_kw = stats.kruskal(*season_groups.values())

# Tamanho do efeito eta-squared
N_total = sum(len(g) for g in season_groups.values())
eta2    = (kw_stat - len(season_groups) + 1) / (N_total - len(season_groups))

# ── Post-hoc: Mann-Whitney com correção de Bonferroni ────────────────────────
pairs       = list(combinations(SEASON_ORDER, 2))
alpha_bonf  = 0.05 / len(pairs)
posthoc     = []
for a, b in pairs:
    u, p = stats.mannwhitneyu(season_groups[a], season_groups[b],
                               alternative='two-sided')
    sig = ('***' if p < 0.001 else '**' if p < 0.01 else
           '*'   if p < alpha_bonf else 'ns')
    posthoc.append((a, b, u, p, sig))

print("=" * 60)
print("  RESULTADOS — KRUSKAL-WALLIS")
print("=" * 60)
for s, g in season_groups.items():
    print(f"  {s:12}: n={len(g):4}  μ={g.mean():.2f}  "
          f"Md={g.median():.2f}  σ={g.std():.2f}")
print("-" * 60)
print(f"  H  = {kw_stat:.4f}")
print(f"  p  = {p_kw:.6f}")
print(f"  η² = {eta2:.6f}  (tamanho do efeito)")
print("=" * 60)
print(f"  → {'Rejeita-se H0.' if p_kw < 0.05 else 'Não se rejeita H0.'}")
print()
print("  POST-HOC (Mann-Whitney + Bonferroni α={:.4f})".format(alpha_bonf))
print("-" * 60)
for a, b, u, p, sig in posthoc:
    print(f"  {a:12} vs {b:12}: U={u:,.0f}  p={p:.4f}  {sig}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 4 — GRÁFICO POLAR
# ─────────────────────────────────────────────────────────────────────────────

plt.rcParams['font.family'] = FONT_FAMILY

ANGLES_N = len(VALUES) + PAD * len(np.unique(GROUP))
ANGLES   = np.linspace(0, 2 * np.pi, num=ANGLES_N, endpoint=False)
WIDTH    = (2 * np.pi) / len(ANGLES)

GROUPS_SIZE = [len(df_sorted[df_sorted['group'] == g]) for g in SEASON_ORDER]
offset = 0
IDXS   = []
for size in GROUPS_SIZE:
    IDXS += list(range(offset + PAD, offset + size + PAD))
    offset += size + PAD

fig, ax = plt.subplots(figsize=(14, 14),
                        subplot_kw={'projection': 'polar'},
                        facecolor=BG_COLOR)
ax.set_theta_offset(OFFSET)
ax.set_facecolor(BG_COLOR)
ax.set_ylim(-15, max(VALUES) + 5)
ax.set_frame_on(False)
ax.set_xticks([])
ax.set_yticks([])

# ── Barras ────────────────────────────────────────────────────────────────────
ax.bar(ANGLES[IDXS], VALUES, width=WIDTH,
       color=COLORS, edgecolor=BG_COLOR, linewidth=0.8, alpha=0.92)

# ── Etiquetas das barras (Item + Tamanho) ─────────────────────────────────────
for angle, value, label in zip(ANGLES[IDXS], VALUES, LABELS):
    rotation  = np.rad2deg(angle + OFFSET)
    alignment = 'left'
    if 90 < rotation % 360 < 270:
        rotation  += 180
        alignment  = 'right'
    ax.text(x=angle, y=value + 0.5, s=label,
            ha=alignment, va='center',
            rotation=rotation, rotation_mode='anchor',
            fontsize=LABEL_SIZE, fontweight='bold', color=WHITE)

# ── Nomes das estações no centro ──────────────────────────────────────────────
offset_g = 0
for idx_g, (group, size) in enumerate(zip(SEASON_ORDER, GROUPS_SIZE)):
    x_pos = np.mean(ANGLES[offset_g + PAD: offset_g + size + PAD])
    ax.text(x_pos, -8, group.upper(),
            color=GROUP_COLORS[idx_g], fontsize=GROUP_SIZE,
            fontweight='black', ha='center', va='center')
    offset_g += size + PAD

# ── Anotação Kruskal-Wallis ───────────────────────────────────────────────────
sig_kw = ('p < 0.001 ***' if p_kw < 0.001 else
          'p < 0.01 **'   if p_kw < 0.01  else
          'p < 0.05 *'    if p_kw < 0.05  else
          'p ≥ 0.05 ns')
ax.annotate(
    f"Kruskal-Wallis  H = {kw_stat:.2f}\n{sig_kw}",
    xy=(0.5, 0.08), xycoords='figure fraction',
    ha='center', va='center', color=WHITE, fontsize=ANNOT_SIZE,
    bbox=dict(boxstyle='round,pad=0.5', facecolor=BORDER_COLOR,
              edgecolor=MUTED, alpha=0.9)
)

# ── Legenda ───────────────────────────────────────────────────────────────────
legend_handles = [
    mpatches.Patch(color=brand_colors[item], label=item)
    for item in top_items
]
ax.legend(handles=legend_handles, loc='upper right',
          bbox_to_anchor=(1.18, 1.08),
          fontsize=10, framealpha=0.7,
          facecolor=CARD_COLOR, edgecolor=BORDER_COLOR,
          labelcolor=WHITE)

# ── Título ────────────────────────────────────────────────────────────────────
fig.suptitle(TITLE_POLAR, size=TITLE_SIZE, fontweight='bold',
             color=WHITE, y=0.98)

plt.tight_layout()
plt.savefig(OUT_POLAR, dpi=DPI, bbox_inches='tight', facecolor=BG_COLOR)
plt.show()
print(f"\nGráfico guardado: {OUT_POLAR}")

# ─────────────────────────────────────────────────────────────────────────────
# SECÇÃO 5 — QQ PLOT (2×2)
# ─────────────────────────────────────────────────────────────────────────────

fig2, axes = plt.subplots(2, 2, figsize=(12, 10), facecolor=BG_COLOR)
fig2.suptitle(TITLE_QQ, color=WHITE, fontsize=TITLE_SIZE,
              fontweight='bold', y=1.01)

season_colors = dict(zip(SEASON_ORDER, ITEM_COLORS))

for ax_qq, season in zip(axes.flat, SEASON_ORDER):
    grp = season_groups[season]
    cor = season_colors[season]
    ax_qq.set_facecolor(CARD_COLOR)

    (osm, osr), (slope, intercept, r) = stats.probplot(grp, dist='norm')
    x_line = np.array([osm[0], osm[-1]])
    ax_qq.plot(x_line, slope * x_line + intercept,
               color=WHITE, linewidth=1.6, linestyle='--',
               label='Normal teórica', zorder=2)
    ax_qq.scatter(osm, osr, color=cor, alpha=0.3, s=6, zorder=3)

    # R²
    ax_qq.text(0.05, 0.93, f'R² = {r**2:.4f}',
               transform=ax_qq.transAxes, color=WHITE,
               fontsize=10, fontweight='bold',
               bbox=dict(boxstyle='round,pad=0.3', facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))
    # Shapiro
    _, p_sw = stats.shapiro(grp.sample(min(300, len(grp)), random_state=42))
    normal_str = 'Normal ✓' if p_sw >= 0.05 else 'Não Normal ✗'
    ax_qq.text(0.05, 0.81, f'Shapiro p={p_sw:.4f}\n{normal_str}',
               transform=ax_qq.transAxes, color=cor, fontsize=9,
               bbox=dict(boxstyle='round,pad=0.3', facecolor=BORDER_COLOR,
                         edgecolor=MUTED, alpha=0.85))

    ax_qq.set_title(season, color=cor, fontsize=12,
                    fontweight='bold', pad=10)
    ax_qq.set_xlabel('Quantis Teóricos (Normal)', color=MUTED, fontsize=10)
    ax_qq.set_ylabel('Quantis Observados', color=MUTED, fontsize=10)
    ax_qq.tick_params(colors=MUTED, labelsize=9)
    ax_qq.grid(color=BORDER_COLOR, linewidth=0.5, linestyle='--', alpha=0.5)
    ax_qq.set_axisbelow(True)
    for sp in ax_qq.spines.values():
        sp.set_edgecolor(BORDER_COLOR)
    ax_qq.legend(framealpha=0, labelcolor=MUTED, fontsize=9)

plt.tight_layout()
plt.savefig(OUT_QQ, dpi=DPI, bbox_inches='tight', facecolor=BG_COLOR)
plt.show()
print(f"QQ Plot guardado: {OUT_QQ}")
