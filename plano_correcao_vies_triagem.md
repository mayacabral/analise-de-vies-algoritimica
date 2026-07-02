# Plano de Correção do Viés na Triagem de Currículos — com Intervenção em Código

> Análise do notebook `01_triagem_curriculos.ipynb` e proposta de correção
> implementada em `01_triagem_curriculos_corrigido.py`.

---

## 1. Diagnóstico do notebook original

O notebook **demonstra** o problema, mas não o corrige. Dois defeitos estruturais:

| Onde | Trecho | Problema |
|---|---|---|
| Geração dos dados | `np.where(genero == "Homem", 1.25, -0.35)` soma ao `score_historico` | O **rótulo-alvo é enviesado**: gênero influencia a aprovação, mesmo não sendo competência. |
| Treino do modelo | `X = pd.get_dummies(df[["genero", ...]])` | O modelo usa **`genero` como variável** e é treinado no rótulo enviesado → aprende "sucesso = ser homem". |

**Evidência da saída:** a taxa de aprovação prevista para mulheres fica muito abaixo
da de homens, e `genero_Mulher` aparece entre as variáveis mais importantes — inclusive
entre candidatos igualmente qualificados (nota ≥ 80 e experiência ≥ 3).

**Classificação do problema:** viés algorítmico discriminatório (*bias in, bias out*),
originado nos **dados/rótulo**, propagado pelo **modelo** e agravado pela **operação**
(reprovação automática).

---

## 2. Intervenções implementadas no código

O arquivo `01_triagem_curriculos_corrigido.py` aplica quatro correções e compara
três cenários com uma **auditoria de equidade**.

### Correção 1 — Remover o atributo sensível (e proxies) das features
```python
# ANTES:  features=["genero", "anos_experiencia", "curso_tecnico", "nota_teste"]
# DEPOIS: features=["anos_experiencia", "curso_tecnico", "nota_teste"]  # sem gênero
```
> Necessário, mas **não suficiente**: se houvesse proxies (nome, lacunas no currículo),
> eles precisariam ser tratados também.

### Correção 2 — Reponderação dos dados (*reweighing* de Kamiran & Calders)
Pré-processamento que dá mais peso às combinações (grupo, rótulo) sub-representadas
— ex.: *mulheres aprovadas* — quebrando a correlação gênero↔rótulo no treino, **sem
alterar os dados**:
```python
p_esperado = P(grupo) * P(rotulo)
p_observado = P(grupo, rotulo)
peso = p_esperado / p_observado          # -> passado como sample_weight no .fit()
```

### Correção 3 — Alvo baseado em **mérito** (rótulo sem gênero)
A causa-raiz é o rótulo. O ideal é treinar em desempenho real, não na decisão
histórica enviesada:
```python
# score de mérito = mesma fórmula SEM o termo de gênero
aprovado_merito = (score_merito > np.percentile(score_merito, 65)).astype(int)
```

### Correção 4 — Operação como **ranking + human-in-the-loop**
A IA prioriza para revisão humana; **nunca elimina candidato sozinha**:
```python
teste["score_ia"] = modelo.predict_proba(X_te)[:, 1]   # score contínuo
ranking = teste.sort_values("score_ia", ascending=False).head(10)  # RH revisa
```

---

## 3. Auditoria de equidade (como medir se corrigiu)

Implementada em `auditar_equidade(...)`:

- **Paridade demográfica** — diferença entre as taxas de aprovação dos grupos.
- **Disparate impact / regra dos 80%** — razão `min/max` das taxas; `< 0.8` reprova.
- **Candidatos igualmente qualificados** — entre nota ≥ 80 e exp ≥ 3, a aprovação
  deve independer do gênero (métrica ética central).
- **Importância das variáveis** — checar se gênero/proxies pesam na decisão.

---

## 4. Resultados (antes × depois)

| Cenário | Paridade (Mulher − Homem) | Disparate impact (≥ 0,8) |
|---|---|---|
| **A) Enviesado** (original) | **−0,274** | **0,43 ❌** |
| **B) Sem gênero + reweighing** | +0,066 | 0,77 ↑ |
| **C) Alvo de mérito** | +0,131 | — (ver nota) |

- No **Cenário A**, mulheres são sistematicamente preteridas (disparate impact 0,43,
  bem abaixo do limite legal de 0,8); `genero_Mulher` está entre as variáveis mais
  importantes.
- No **Cenário B**, as taxas se aproximam (paridade ≈ 0) e a razão sobe para ~0,77;
  o gênero **desaparece** das variáveis do modelo.
- No **Cenário C**, o gênero não é usado; qualquer diferença residual reflete
  **competência real**, não discriminação — por isso a auditoria não se baseia só na
  razão de paridade, mas também na importância das variáveis e nos qualificados.

> Observação importante: **queda de acurácia** no Cenário B (0,80 → 0,71) é
> **esperada e desejável** — o modelo deixa de acertar um rótulo que era injusto.

---

## 5. Governança (fora do código, mas indispensável)

- **Responsável nomeado** pela conformidade ética do sistema (*accountability*).
- **Auditoria periódica** + documentação (*model card* / *datasheet*).
- **LGPD (art. 20):** direito à revisão humana e transparência dos critérios.
- **Canal de contestação** para o candidato.
- **Monitoramento contínuo** da disparidade em produção (detecção de *drift*).

---

## 6. Lições centrais

1. **Eficiência não é neutralidade** — automatizar um processo injusto o torna injusto
   em escala e com verniz de objetividade.
2. **O dado carrega história** — treinar no passado é arriscar-se a automatizar seus erros.
3. **Remover a variável sensível não basta** — é preciso tratar proxies, o rótulo e a métrica.
4. **Ética por design** — equidade é requisito do projeto, medida com métricas próprias,
   não um remendo posterior.

---

### Como executar
```bash
python 01_triagem_curriculos_corrigido.py
```
Requer `pandas`, `numpy` e `scikit-learn`.
