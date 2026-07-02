"""
================================================================================
Triagem de Currículos — VERSÃO CORRIGIDA (intervenção ética em código)
================================================================================

Problema (do notebook original 01_triagem_curriculos.ipynb):
    - O rótulo `aprovado_historico` foi construído com o gênero influenciando a
      decisão (Homem +1.25 / Mulher -0.35), ou seja, é um alvo ENVIESADO.
    - O modelo era treinado nesse rótulo E usando `genero` como variável.
    - Resultado: a IA aprendia "sucesso = ser homem" e reproduzia a exclusão.

Este script demonstra, com código real, quatro intervenções:
    1. Remoção do atributo sensível (e proxies) das features.
    2. Reponderação dos dados (reweighing de Kamiran & Calders) para quebrar a
       correlação gênero <-> rótulo no treino.
    3. Construção de um alvo BASEADO EM MÉRITO (sem gênero) como referência ideal.
    4. Operação como RANKING + human-in-the-loop, em vez de reprovação automática.

Além disso, implementa uma AUDITORIA DE EQUIDADE (paridade demográfica, regra dos
80% / disparate impact, e aprovação entre candidatos igualmente qualificados),
comparando o modelo enviesado com o corrigido.

Dependências: pandas, numpy, scikit-learn  (sem bibliotecas externas de fairness).
Uso:  python 01_triagem_curriculos_corrigido.py
================================================================================
"""

import sys
import numpy as np
import pandas as pd
from sklearn.tree import DecisionTreeClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Garante acentuação correta ao imprimir no console do Windows.
try:
    sys.stdout.reconfigure(encoding="utf-8")
except Exception:
    pass

RANDOM_STATE = 42
ATRIBUTO_SENSIVEL = "genero"
GRUPO_DESFAVORECIDO = "Mulher"
GRUPO_FAVORECIDO = "Homem"


# ------------------------------------------------------------------------------
# 1. DADOS
#    Reproduz a base enviesada do notebook (para demonstrar o problema) e cria
#    também um rótulo justo, baseado apenas em competências.
# ------------------------------------------------------------------------------
def gerar_dados(n=1000, seed=RANDOM_STATE):
    rng = np.random.default_rng(seed)

    genero = rng.choice(["Homem", "Mulher"], size=n, p=[0.60, 0.40])
    anos_experiencia = rng.poisson(2.5, size=n).clip(0, 8)
    curso_tecnico = rng.choice([0, 1], size=n, p=[0.35, 0.65])
    nota_teste = rng.normal(74, 11, size=n).clip(35, 100)

    # ---- Rótulo ENVIESADO (como no notebook original): gênero pesa na decisão.
    score_hist = (
        0.40 * anos_experiencia
        + 0.055 * nota_teste
        + 1.10 * curso_tecnico
        + np.where(genero == "Homem", 1.25, -0.35)   # <-- viés injetado
        + rng.normal(0, 0.8, size=n)
    )
    aprovado_historico = (score_hist > np.percentile(score_hist, 65)).astype(int)

    # ---- Rótulo JUSTO (intervenção nº 3): mesma regra SEM o termo de gênero.
    score_merito = (
        0.40 * anos_experiencia
        + 0.055 * nota_teste
        + 1.10 * curso_tecnico
        + rng.normal(0, 0.8, size=n)
    )
    aprovado_merito = (score_merito > np.percentile(score_merito, 65)).astype(int)

    return pd.DataFrame({
        "genero": genero,
        "anos_experiencia": anos_experiencia,
        "curso_tecnico": curso_tecnico,
        "nota_teste": nota_teste.round(1),
        "aprovado_historico": aprovado_historico,   # alvo enviesado
        "aprovado_merito": aprovado_merito,         # alvo justo (referência)
    })


# ------------------------------------------------------------------------------
# 2. AUDITORIA DE EQUIDADE
#    Métricas que tornam o viés mensurável.
# ------------------------------------------------------------------------------
def auditar_equidade(df, col_previsao, titulo=""):
    print(f"\n--- Auditoria de equidade: {titulo} ---")

    taxas = df.groupby(ATRIBUTO_SENSIVEL)[col_previsao].mean()
    tx_fav = taxas.get(GRUPO_FAVORECIDO, float("nan"))
    tx_des = taxas.get(GRUPO_DESFAVORECIDO, float("nan"))

    # Paridade demográfica: diferença nas taxas de aprovação entre grupos.
    dpd = tx_des - tx_fav
    # Disparate impact / regra dos 80%: razão entre a menor e a maior taxa.
    di_ratio = (min(tx_fav, tx_des) / max(tx_fav, tx_des)) if max(tx_fav, tx_des) > 0 else float("nan")

    print(f"  Taxa de aprovação  {GRUPO_FAVORECIDO}: {tx_fav:.3f} | "
          f"{GRUPO_DESFAVORECIDO}: {tx_des:.3f}")
    print(f"  Diferença de paridade demográfica (Mulher - Homem): {dpd:+.3f}")
    print(f"  Disparate impact ratio (regra dos 80%): {di_ratio:.3f} "
          f"-> {'OK (>=0.8)' if di_ratio >= 0.8 else 'REPROVA (<0.8)'}")

    # Métrica ética central: entre candidatos IGUALMENTE QUALIFICADOS, a chance
    # de aprovação deveria independer do gênero.
    qualif = df[(df["nota_teste"] >= 80) & (df["anos_experiencia"] >= 3)]
    if len(qualif) and qualif[ATRIBUTO_SENSIVEL].nunique() > 1:
        tq = qualif.groupby(ATRIBUTO_SENSIVEL)[col_previsao].mean()
        print(f"  [Qualificados: nota>=80 e exp>=3] "
              f"{GRUPO_FAVORECIDO}: {tq.get(GRUPO_FAVORECIDO, float('nan')):.3f} | "
              f"{GRUPO_DESFAVORECIDO}: {tq.get(GRUPO_DESFAVORECIDO, float('nan')):.3f}")

    return {"paridade_dif": dpd, "disparate_impact": di_ratio}


# ------------------------------------------------------------------------------
# 3. REPONDERAÇÃO (Kamiran & Calders reweighing) — intervenção de pré-processamento
#    Dá mais peso às combinações (grupo, rótulo) sub-representadas, ex.: mulheres
#    aprovadas, quebrando a correlação gênero<->rótulo sem alterar os dados.
# ------------------------------------------------------------------------------
def calcular_pesos_reweighing(genero, y):
    genero = np.asarray(genero)
    y = np.asarray(y)
    n = len(y)
    pesos = np.ones(n, dtype=float)
    for g in np.unique(genero):
        for c in np.unique(y):
            mask = (genero == g) & (y == c)
            n_gc = mask.sum()
            if n_gc == 0:
                continue
            p_esperado = ((genero == g).mean()) * ((y == c).mean())
            p_observado = n_gc / n
            pesos[mask] = p_esperado / p_observado
    return pesos


# ------------------------------------------------------------------------------
# 4. TREINO E AVALIAÇÃO DE UM CENÁRIO
# ------------------------------------------------------------------------------
def treinar(df, features, alvo, usar_reweighing=False):
    X = pd.get_dummies(df[features], drop_first=True)
    y = df[alvo]

    X_tr, X_te, y_tr, y_te, idx_tr, idx_te = train_test_split(
        X, y, df.index, test_size=0.30, random_state=RANDOM_STATE, stratify=y
    )

    sample_weight = None
    if usar_reweighing:
        sample_weight = calcular_pesos_reweighing(
            df.loc[idx_tr, ATRIBUTO_SENSIVEL].values, y_tr.values
        )

    modelo = DecisionTreeClassifier(max_depth=4, random_state=RANDOM_STATE)
    modelo.fit(X_tr, y_tr, sample_weight=sample_weight)

    teste = df.loc[idx_te].copy()
    teste["previsao_ia"] = modelo.predict(X_te)
    # Score contínuo para uso como RANKING (intervenção nº 4).
    teste["score_ia"] = modelo.predict_proba(X_te)[:, 1]

    acc = accuracy_score(y_te, teste["previsao_ia"])
    importancias = pd.Series(modelo.feature_importances_, index=X.columns)
    return modelo, teste, acc, importancias


# ------------------------------------------------------------------------------
# 5. EXECUÇÃO: compara o cenário enviesado com as correções.
# ------------------------------------------------------------------------------
def main():
    df = gerar_dados()

    print("=" * 78)
    print("BASE E DIAGNÓSTICO INICIAL")
    print("=" * 78)
    print("Taxa histórica de aprovação por gênero (rótulo enviesado):")
    print(df.groupby("genero")["aprovado_historico"].mean().round(3).to_string())
    print("\nMédias de competência por gênero (perfis são semelhantes):")
    print(df.groupby("genero")[["anos_experiencia", "curso_tecnico", "nota_teste"]]
          .mean().round(2).to_string())

    # ---------------------------------------------------------------- CENÁRIO A
    print("\n" + "=" * 78)
    print("CENÁRIO A (ORIGINAL/ENVIESADO): alvo=histórico, features incluem gênero")
    print("=" * 78)
    _, teste_a, acc_a, imp_a = treinar(
        df,
        features=["genero", "anos_experiencia", "curso_tecnico", "nota_teste"],
        alvo="aprovado_historico",
        usar_reweighing=False,
    )
    print(f"Acurácia (vs rótulo enviesado): {acc_a:.3f}")
    print("Importância das variáveis:")
    print(imp_a.sort_values(ascending=False).round(3).to_string())
    metr_a = auditar_equidade(teste_a, "previsao_ia", "Cenário A (enviesado)")

    # ---------------------------------------------------------------- CENÁRIO B
    print("\n" + "=" * 78)
    print("CENÁRIO B (CORREÇÃO 1+2): remove gênero das features + reponderação")
    print("=" * 78)
    _, teste_b, acc_b, imp_b = treinar(
        df,
        features=["anos_experiencia", "curso_tecnico", "nota_teste"],  # sem gênero
        alvo="aprovado_historico",
        usar_reweighing=True,                                          # reweighing
    )
    print(f"Acurácia (vs rótulo enviesado): {acc_b:.3f}  "
          f"(cair um pouco é ESPERADO: o alvo era injusto)")
    print("Importância das variáveis:")
    print(imp_b.sort_values(ascending=False).round(3).to_string())
    metr_b = auditar_equidade(teste_b, "previsao_ia", "Cenário B (sem gênero + reweighing)")

    # ---------------------------------------------------------------- CENÁRIO C
    print("\n" + "=" * 78)
    print("CENÁRIO C (CORREÇÃO 3): alvo baseado em MÉRITO (sem gênero no rótulo)")
    print("=" * 78)
    _, teste_c, acc_c, imp_c = treinar(
        df,
        features=["anos_experiencia", "curso_tecnico", "nota_teste"],
        alvo="aprovado_merito",
        usar_reweighing=False,
    )
    print(f"Acurácia (vs rótulo de mérito): {acc_c:.3f}")
    print("Importância das variáveis (note: gênero NÃO aparece):")
    print(imp_c.sort_values(ascending=False).round(3).to_string())
    metr_c = auditar_equidade(teste_c, "previsao_ia", "Cenário C (alvo de mérito)")
    print("  OBS.: se ainda houver diferença de taxa entre grupos aqui, ela reflete\n"
          "  competência real (o modelo não usa gênero), e não discriminação. Por isso\n"
          "  a auditoria olha TAMBÉM importância das variáveis e candidatos qualificados,\n"
          "  não apenas a razão de paridade isolada.")

    # ------------------------------------------------- CORREÇÃO 4: HUMAN-IN-THE-LOOP
    print("\n" + "=" * 78)
    print("CORREÇÃO 4 (OPERAÇÃO): IA gera RANKING, não reprovação automática")
    print("=" * 78)
    ranking = (teste_c.sort_values("score_ia", ascending=False)
               [["genero", "anos_experiencia", "curso_tecnico", "nota_teste", "score_ia"]]
               .head(10).reset_index(drop=True))
    ranking["score_ia"] = ranking["score_ia"].round(3)
    print("Top 10 candidatos priorizados para revisão HUMANA (não são aprovações):")
    print(ranking.to_string(index=True))
    print("\n-> O RH revisa a lista priorizada; a IA nunca elimina alguém sozinha.")

    # ---------------------------------------------------------------- RESUMO
    print("\n" + "=" * 78)
    print("RESUMO COMPARATIVO (disparidade menor = mais justo)")
    print("=" * 78)
    resumo = pd.DataFrame(
        {
            "Cenário": ["A) Enviesado", "B) Sem gênero + reweighing", "C) Alvo de mérito"],
            "Paridade (Mulher-Homem)": [metr_a["paridade_dif"], metr_b["paridade_dif"], metr_c["paridade_dif"]],
            "Disparate impact (>=0.8)": [metr_a["disparate_impact"], metr_b["disparate_impact"], metr_c["disparate_impact"]],
        }
    ).round(3)
    print(resumo.to_string(index=False))
    print("\nLeitura: o Cenário A tende a excluir mulheres (paridade negativa e "
          "disparate impact < 0.8). As correções aproximam as taxas e elevam a razão "
          "para >= 0.8 (regra dos 80%).")


if __name__ == "__main__":
    main()
