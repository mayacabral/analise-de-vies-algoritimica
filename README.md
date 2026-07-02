# Análise de Viés Algorítmico — Triagem de Currículos

Estudo de caso de **Ética e Dados**: um sistema de IA de triagem de currículos que,
treinado com o histórico de contratações de uma empresa de quadro majoritariamente
masculino, passou a **reproduzir a exclusão de mulheres** (o clássico *bias in, bias
out*). Este repositório **reproduz o problema em código, aplica correções e mede a
equidade** antes e depois.

## Conteúdo

| Arquivo | Descrição |
|---|---|
| `01_triagem_curriculos.ipynb` | Notebook original que **demonstra** o viés. |
| `01_triagem_curriculos.xlsx` | Base de dados de apoio. |
| `01_triagem_curriculos_corrigido.py` | **Código corrigido**: 4 intervenções + auditoria de equidade. |
| `gerar_graficos.py` | Gera as figuras comparativas (pasta `figuras/`). |
| `gerar_relatorio_pdf.py` | Monta o relatório final em PDF. |
| `plano_correcao_vies_triagem.md` | Plano técnico detalhado das correções. |
| `roteiro_seminario.md` | Roteiro de fala para apresentação em seminário. |
| `relatorio_etica_triagem.pdf` | Relatório final (7 páginas, com gráficos). |

## As quatro intervenções

1. **Remover o atributo sensível** (e proxies) das variáveis do modelo.
2. **Reponderação dos dados** (*reweighing* de Kamiran & Calders, 2012).
3. **Alvo baseado em mérito** — corrigir a causa-raiz, que é o rótulo enviesado.
4. **Operação como ranking + humano no circuito** (LGPD, art. 20).

## Resultados

| Cenário | Acurácia | Disparate impact (≥ 0,8) |
|---|---|---|
| A) Enviesado (com gênero) | 0,80 | **0,43 ❌** |
| B) Sem gênero + reweighing | 0,71 | 0,77 ↑ |
| C) Alvo de mérito | 0,79 | — (ver relatório) |

> A queda de acurácia em (B) é **esperada e desejável**: o modelo deixa de acertar um
> rótulo que era injusto. Equidade medida pela **regra dos 80%** (padrão
> antidiscriminação de emprego).

## Como executar

```bash
pip install pandas numpy scikit-learn matplotlib
python 01_triagem_curriculos_corrigido.py   # roda o pipeline e a auditoria
python gerar_graficos.py                     # gera as figuras
python gerar_relatorio_pdf.py                # monta o PDF
```
