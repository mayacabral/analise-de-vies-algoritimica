"""
Gera as figuras (PNG) usadas na apresentação do seminário.
Reutiliza as funções de 01_triagem_curriculos_corrigido.py.
Saída: pasta ./figuras/
"""
import os
import importlib.util

import numpy as np
import matplotlib
matplotlib.use("Agg")  # backend sem tela (salva em arquivo)
import matplotlib.pyplot as plt

# Importa o módulo corrigido mesmo com nome iniciado por número.
spec = importlib.util.spec_from_file_location("corr", "01_triagem_curriculos_corrigido.py")
corr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corr)

OUT = "figuras"
os.makedirs(OUT, exist_ok=True)
COR_H, COR_M = "#4C72B0", "#DD8452"  # Homem / Mulher

df = corr.gerar_dados()

# Roda os três cenários.
_, teste_a, acc_a, imp_a = corr.treinar(
    df, ["genero", "anos_experiencia", "curso_tecnico", "nota_teste"],
    "aprovado_historico", usar_reweighing=False)
_, teste_b, acc_b, imp_b = corr.treinar(
    df, ["anos_experiencia", "curso_tecnico", "nota_teste"],
    "aprovado_historico", usar_reweighing=True)
_, teste_c, acc_c, imp_c = corr.treinar(
    df, ["anos_experiencia", "curso_tecnico", "nota_teste"],
    "aprovado_merito", usar_reweighing=False)


def taxas(teste, col="previsao_ia"):
    t = teste.groupby("genero")[col].mean()
    return t.get("Homem", 0), t.get("Mulher", 0)


# ---- Figura 1: taxa histórica de aprovação por gênero (o viés na origem) ----
h, m = df.groupby("genero")["aprovado_historico"].mean().reindex(["Homem", "Mulher"])
fig, ax = plt.subplots(figsize=(6, 4))
ax.bar(["Homem", "Mulher"], [h, m], color=[COR_H, COR_M])
for i, v in enumerate([h, m]):
    ax.text(i, v + 0.01, f"{v:.1%}", ha="center", fontweight="bold")
ax.set_title("Fig. 1 — Aprovação histórica por gênero (rótulo enviesado)")
ax.set_ylabel("Taxa de aprovação")
ax.set_ylim(0, 0.6)
fig.tight_layout()
fig.savefig(f"{OUT}/fig1_vies_historico.png", dpi=130)
plt.close(fig)

# ---- Figura 2: taxa prevista por gênero — Cenário A vs B (antes x depois) ----
ha, ma = taxas(teste_a)
hb, mb = taxas(teste_b)
x = np.arange(2)
w = 0.35
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(x - w/2, [ha, hb], w, label="Homem", color=COR_H)
ax.bar(x + w/2, [ma, mb], w, label="Mulher", color=COR_M)
ax.set_xticks(x)
ax.set_xticklabels(["A) Enviesado\n(com gênero)", "B) Corrigido\n(sem gênero + reweighing)"])
ax.set_ylabel("Taxa de aprovação prevista")
ax.set_title("Fig. 2 — Aprovação prevista por gênero: antes x depois")
for xi, (vh, vm) in zip(x, [(ha, ma), (hb, mb)]):
    ax.text(xi - w/2, vh + 0.005, f"{vh:.0%}", ha="center", fontsize=9)
    ax.text(xi + w/2, vm + 0.005, f"{vm:.0%}", ha="center", fontsize=9)
ax.legend()
fig.tight_layout()
fig.savefig(f"{OUT}/fig2_antes_depois.png", dpi=130)
plt.close(fig)


# ---- Figura 3: disparate impact por cenário (regra dos 80%) ----
def di(teste):
    h, m = taxas(teste)
    return min(h, m) / max(h, m) if max(h, m) > 0 else 0

vals = [di(teste_a), di(teste_b), di(teste_c)]
labels = ["A) Enviesado", "B) Sem gênero\n+ reweighing", "C) Alvo de\nmérito"]
cores = ["#C44E52" if v < 0.8 else "#55A868" for v in vals]
fig, ax = plt.subplots(figsize=(7, 4.5))
ax.bar(labels, vals, color=cores)
ax.axhline(0.8, ls="--", color="black", lw=1)
ax.text(2.4, 0.81, "limite legal 0,8 (regra dos 80%)", ha="right", fontsize=9)
for i, v in enumerate(vals):
    ax.text(i, v + 0.02, f"{v:.2f}", ha="center", fontweight="bold")
ax.set_ylabel("Disparate impact ratio (min/max)")
ax.set_title("Fig. 3 — Equidade por cenário (mais alto = mais justo)")
ax.set_ylim(0, 1.05)
fig.tight_layout()
fig.savefig(f"{OUT}/fig3_disparate_impact.png", dpi=130)
plt.close(fig)

# ---- Figura 4: importância das variáveis — A vs B ----
fig, axes = plt.subplots(1, 2, figsize=(11, 4.5), sharey=True)
for ax, imp, tit in zip(axes, [imp_a, imp_b],
                        ["A) Enviesado (gênero pesa)", "B) Corrigido (gênero ausente)"]):
    s = imp.sort_values()
    cores = ["#C44E52" if "genero" in str(i) else "#4C72B0" for i in s.index]
    ax.barh(s.index, s.values, color=cores)
    ax.set_title(tit)
    ax.set_xlabel("Importância")
fig.suptitle("Fig. 4 — Importância das variáveis: o gênero deixa de ser usado")
fig.tight_layout()
fig.savefig(f"{OUT}/fig4_importancia_variaveis.png", dpi=130)
plt.close(fig)

print("Figuras geradas em ./figuras/:")
for f in sorted(os.listdir(OUT)):
    print("  -", f)
print(f"\nAcurácias -> A: {acc_a:.3f} | B: {acc_b:.3f} | C: {acc_c:.3f}")
print(f"Disparate impact -> A: {vals[0]:.2f} | B: {vals[1]:.2f} | C: {vals[2]:.2f}")
