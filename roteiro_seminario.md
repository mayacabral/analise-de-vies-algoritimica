# Roteiro de Seminário — Viés Algorítmico na Triagem de Currículos
### Ética e Dados · roteiro de fala + fundamentação das decisões técnicas

> **Como usar:** cada seção = 1 slide. Em *"Fala"* está o texto para narrar; em
> *"Fundamentação"* está o porquê técnico/ético de cada decisão (para responder a
> perguntas). Duração estimada: **12–15 min**. Figuras na pasta `./figuras/`.

---

## Slide 1 — Abertura

**Fala:**
"Boa tarde. Vou apresentar um caso clássico de ética em dados: um sistema de IA que
fazia a triagem de currículos e passou a aprovar quase só homens. Mais do que apontar
o problema, nós o **reproduzimos em código** e o **corrigimos**, medindo o resultado.
O caso resume uma frase que vai guiar toda a fala: *automatizar um processo injusto
não o torna neutro — apenas o torna injusto em escala.*"

**Fundamentação:** ancorar o seminário em uma tese verificável, não em opinião.

---

## Slide 2 — O caso

**Fala:**
"Uma empresa de tecnologia criou uma IA para triar currículos de estágio em
programação, para poupar tempo do RH. Meses depois, um técnico notou que quase todos
os aprovados eram homens — mesmo havendo mulheres com formação e experiência
equivalentes. Investigando, descobriu-se a causa: o modelo fora treinado com o
**histórico de contratações da própria empresa**, de quadro majoritariamente
masculino. A IA aprendeu esse padrão e passou a reproduzi-lo."

**Fundamentação:** é o caso real da **Amazon (2018)**, que abandonou uma ferramenta de
recrutamento que penalizava currículos com a palavra *"women's"*. Não é hipótese.

---

## Slide 3 — Nomeando o problema: *bias in, bias out*

**Fala:**
"O problema tem nome: **viés algorítmico**. O algoritmo não inventou o preconceito —
ele o **herdou dos dados**. E há um agravante: como a decisão vem de uma máquina, ela
ganha um verniz de objetividade que a torna mais difícil de contestar. Chamamos isso
de *bias in, bias out* — entra viés, sai viés."

**Fundamentação:** classificamos o problema em três camadas — **dados** (rótulo
enviesado), **modelo** (usa o atributo sensível) e **operação** (reprovação
automática). A correção precisa atacar as três.

---

## Slide 4 — Como reproduzimos o viés em código

**Fala:**
"Para estudar o problema, geramos uma base sintética de 1.000 candidatos com quatro
atributos: gênero, anos de experiência, curso técnico e nota no teste. O ponto-chave é
que, ao construir o rótulo 'aprovado no histórico', nós **injetamos o viés de
propósito**: ser homem somava pontos, ser mulher subtraía — mesmo isso não sendo
competência."

**Fundamentação (mostrar o trecho):**
```python
score_historico = (0.40*anos_experiencia + 0.055*nota_teste + 1.10*curso_tecnico
                   + np.where(genero == "Homem", 1.25, -0.35)   # <- viés injetado
                   + ruído)
```
Decisão: usar **dados sintéticos** dá controle total — sabemos exatamente qual é a
"verdade justa", o que permite medir se a correção funcionou. Com dados reais isso
seria impossível.

---

## Slide 5 — O diagnóstico (Fig. 1)

**Fala:**
"Olhem a Figura 1. As competências médias de homens e mulheres na base são
praticamente iguais. Mesmo assim, a taxa de aprovação histórica é de **47% para
homens e apenas 16% para mulheres**. Perfis equivalentes, resultados opostos — é a
assinatura de discriminação."

*(Mostrar `figuras/fig1_vies_historico.png`)*

**Fundamentação:** comparar grupos com **competência semelhante** é o teste ético
central. Diferença de resultado sem diferença de mérito = viés.

---

## Slide 6 — O erro que o notebook original cometia

**Fala:**
"O sistema original cometia dois erros de uma vez: **treinava nesse rótulo enviesado**
e ainda **usava o gênero como variável de entrada**. Resultado: o modelo aprendeu que
'gênero' era um bom preditor de sucesso. Na Figura 4, à esquerda, o gênero aparece em
vermelho entre as variáveis mais importantes do modelo."

*(Mostrar `figuras/fig4_importancia_variaveis.png` — lado esquerdo)*

**Fundamentação:** o modelo é uma **árvore de decisão** (`max_depth=4`) — escolhida
por ser **interpretável**: conseguimos ler a importância de cada variável, o que é um
requisito de ética (explicabilidade). Um modelo caixa-preta esconderia isso.

---

## Slide 7 — Correção 1: remover o atributo sensível

**Fala:**
"Primeira correção, a mais óbvia: **tirar o gênero das variáveis**. Necessária, mas eu
já adianto: **não é suficiente**. Se existissem 'proxies' — nome, foto, lacunas no
currículo por licença-maternidade — o viés voltaria por essas portas dos fundos."

**Fundamentação:** isso se chama **discriminação indireta**. Por isso não paramos aqui
e adicionamos uma segunda camada de correção.

---

## Slide 8 — Correção 2: reponderação dos dados (reweighing)

**Fala:**
"Segunda correção: **reponderar os dados**. Sem apagar nem inventar registros, damos
mais peso às combinações sub-representadas — no caso, 'mulheres aprovadas'. Isso quebra
a associação estatística entre gênero e aprovação durante o treino."

**Fundamentação (a fórmula):**
```python
peso = P(grupo) * P(rótulo) / P(grupo, rótulo)   # -> sample_weight no .fit()
```
É o método **reweighing de Kamiran & Calders (2012)**, uma técnica consagrada de
*pré-processamento* para *fairness*. Escolhemos ele por ser transparente e não alterar
os dados originais — apenas o peso que cada exemplo tem no aprendizado.

---

## Slide 9 — O resultado: antes × depois (Fig. 2 e 3)

**Fala:**
"E funcionou. Na Figura 2, a barra das mulheres, que era muito menor, se equilibra com
a dos homens. Para medir isso objetivamente usamos o **disparate impact** — a razão
entre a menor e a maior taxa de aprovação. A lei usa o limite de **0,8**, a 'regra dos
80%'. Na Figura 3: o modelo enviesado tinha **0,43** — reprovado. Após a correção,
subiu para **0,77**, quase no limite legal, com a diferença de paridade caindo de
−0,27 para praticamente zero."

*(Mostrar `figuras/fig2_antes_depois.png` e `figuras/fig3_disparate_impact.png`)*

**Fundamentação:** a **regra dos 80% (four-fifths rule)** vem da legislação
antidiscriminação de emprego dos EUA (EEOC) e é o padrão de fato para auditar
*disparate impact*. Usar um critério externo e reconhecido evita que a régua seja
arbitrária.

---

## Slide 10 — O ponto que mais gera debate: a acurácia caiu

**Fala:**
"Aqui vem o ponto que mais provoca discussão: a acurácia caiu de **0,80 para 0,71**.
Isso é um problema? **Não — é o objetivo.** A acurácia media o quanto o modelo acertava
um rótulo que era **injusto**. Acertar menos um alvo enviesado significa exatamente
deixar de reproduzir a injustiça. Precisão e justiça, aqui, estão em tensão, e nós
escolhemos conscientemente a justiça."

**Fundamentação:** este é o conceito de **fairness-accuracy trade-off**. A decisão de
qual priorizar é **ética, não técnica** — e por isso precisa ser explícita e assumida
por um responsável humano.

---

## Slide 11 — Correção 3: a raiz é o rótulo

**Fala:**
"A correção mais profunda ataca a raiz: **trocar o alvo**. Em vez de aprender com 'quem
foi contratado no passado', o ideal é aprender com o **desempenho real de quem já está
no cargo**. No nosso experimento, criamos um rótulo de mérito com a mesma fórmula, mas
**sem o termo de gênero**. Aí o modelo não tem de onde tirar o viés."

**Fundamentação:** as duas correções anteriores tratam o sintoma; esta trata a causa.
Em produção, exige repensar **qual dado se usa como verdade** — decisão de governança,
não de código.

---

## Slide 12 — Correção 4: como o sistema opera

**Fala:**
"Última correção, sobre o **uso**. Mudamos a IA de 'juíza' para 'assistente': em vez de
reprovar automaticamente, ela gera um **ranking de prioridade** que o RH revisa. A
pessoa decide; a máquina apenas organiza. É o princípio do **humano no circuito**."

**Fundamentação:** alinhado à **LGPD, art. 20**, que garante ao cidadão o **direito à
revisão humana** de decisões automatizadas. Reduz o dano de qualquer erro residual:
ninguém é eliminado só por um algoritmo.

---

## Slide 13 — Não basta corrigir: é preciso governar

**Fala:**
"Nenhuma dessas correções se sustenta sem **governança**. Quatro pilares:
um **responsável nomeado** pela conformidade; **auditoria periódica** com documentação;
**transparência e direito de contestação** para o candidato; e **monitoramento
contínuo**, porque o viés pode voltar com o tempo."

**Fundamentação:** viés não é bug que se conserta uma vez — é risco que se **monitora**.
Modelos sofrem *drift*: mudam com dados novos.

---

## Slide 14 — Conclusão

**Fala:**
"Fecho com quatro lições:
1. **Eficiência não é neutralidade** — automatizar o injusto o escala.
2. **O dado carrega história** — treinar no passado é herdar seus erros.
3. **Remover a variável sensível não basta** — é preciso tratar proxies, rótulo e métrica.
4. **Ética por design** — equidade é requisito do projeto, medido com métrica própria,
   não um remendo depois de pronto.
E a prova disso está nos números: saímos de um disparate impact de 0,43 para 0,77
simplesmente **decidindo, de forma fundamentada, priorizar a justiça**. Obrigado."

---

## Anexo — Respostas rápidas para a arguição

| Pergunta provável | Resposta curta |
|---|---|
| "Por que árvore de decisão?" | Interpretável — dá para ler a importância das variáveis (requisito de explicabilidade). |
| "Remover o gênero não resolve tudo?" | Não: o viés vaza por proxies (discriminação indireta). Por isso somamos reweighing. |
| "A acurácia caiu, não piorou?" | Não. A acurácia media acerto de um rótulo injusto; cair é deixar de reproduzir a injustiça. |
| "Isso é legal/obrigatório?" | LGPD art. 20 (revisão humana) e a regra dos 80% (padrão antidiscriminação) fundamentam. |
| "Dados sintéticos valem?" | Sim para demonstração: só com eles sabemos a 'verdade justa' e podemos medir a correção. |
| "Qual a solução definitiva?" | Corrigir o rótulo (Correção 3) + humano no circuito (4) + governança contínua. |

---

### Artefatos do seminário
- `01_triagem_curriculos_corrigido.py` — código com as 4 correções e a auditoria.
- `gerar_graficos.py` — gera as figuras.
- `figuras/fig1..fig4.png` — material visual dos slides.
- `plano_correcao_vies_triagem.md` — plano técnico detalhado.
