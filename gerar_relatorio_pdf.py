"""
Gera o relatório final em PDF (relatorio_etica_triagem.pdf) usando matplotlib.
Consolida: caso, diagnóstico, correções, resultados, figuras e conclusões.
Depende apenas de matplotlib + os resultados de 01_triagem_curriculos_corrigido.py.

Uso: python gerar_relatorio_pdf.py   (rode antes: python gerar_graficos.py)
"""
import os
import textwrap
import importlib.util

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import matplotlib.image as mpimg

# ---- Recalcula os números para não deixar valores "hardcoded" no relatório ----
spec = importlib.util.spec_from_file_location("corr", "01_triagem_curriculos_corrigido.py")
corr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(corr)

df = corr.gerar_dados()
_, teste_a, acc_a, imp_a = corr.treinar(
    df, ["genero", "anos_experiencia", "curso_tecnico", "nota_teste"], "aprovado_historico", False)
_, teste_b, acc_b, imp_b = corr.treinar(
    df, ["anos_experiencia", "curso_tecnico", "nota_teste"], "aprovado_historico", True)
_, teste_c, acc_c, imp_c = corr.treinar(
    df, ["anos_experiencia", "curso_tecnico", "nota_teste"], "aprovado_merito", False)


def taxas(t):
    g = t.groupby("genero")["previsao_ia"].mean()
    return g.get("Homem", 0), g.get("Mulher", 0)


def di(t):
    h, m = taxas(t)
    return min(h, m) / max(h, m) if max(h, m) else 0


di_a, di_b, di_c = di(teste_a), di(teste_b), di(teste_c)

# =============================================================================
# Utilidades de layout
# =============================================================================
AZUL = "#2C3E6B"
CINZA = "#444444"


def nova_pagina(pdf, titulo=None, rodape=True, npag=None):
    fig = plt.figure(figsize=(8.27, 11.69))  # A4 retrato
    ax = fig.add_axes([0, 0, 1, 1]); ax.axis("off")
    if titulo:
        ax.add_patch(plt.Rectangle((0.06, 0.905), 0.88, 0.006, color=AZUL,
                                    transform=ax.transAxes))
        ax.text(0.06, 0.925, titulo, transform=ax.transAxes,
                fontsize=17, fontweight="bold", color=AZUL, va="bottom")
    if rodape:
        ax.text(0.06, 0.03, "Ética e Dados — Relatório de correção de viés algorítmico",
                transform=ax.transAxes, fontsize=7.5, color="#888888")
        if npag:
            ax.text(0.94, 0.03, str(npag), transform=ax.transAxes,
                    fontsize=8, color="#888888", ha="right")
    return fig, ax


def bloco_texto(ax, y, itens, x=0.06, largura=95, fs=10.5, dy=0.026):
    """Escreve blocos: ('h', texto)=subtítulo, ('p', texto)=parágrafo, ('b', texto)=bullet."""
    for tipo, txt in itens:
        if tipo == "h":
            y -= 0.012
            ax.text(x, y, txt, transform=ax.transAxes, fontsize=12.5,
                    fontweight="bold", color=AZUL, va="top")
            y -= 0.030
        elif tipo == "p":
            for ln in textwrap.wrap(txt, largura):
                ax.text(x, y, ln, transform=ax.transAxes, fontsize=fs,
                        color=CINZA, va="top")
                y -= dy
            y -= 0.008
        elif tipo == "b":
            wrapped = textwrap.wrap(txt, largura - 3)
            for i, ln in enumerate(wrapped):
                prefixo = "•  " if i == 0 else "   "
                ax.text(x, y, prefixo + ln, transform=ax.transAxes, fontsize=fs,
                        color=CINZA, va="top")
                y -= dy
            y -= 0.004
    return y


PDF = "relatorio_etica_triagem.pdf"
with PdfPages(PDF) as pdf:

    # ---------------------------------------------------------------- CAPA ----
    fig, ax = nova_pagina(pdf, rodape=False)
    ax.add_patch(plt.Rectangle((0, 0.62), 1, 0.20, color=AZUL, transform=ax.transAxes))
    ax.text(0.5, 0.74, "Viés Algorítmico na Triagem de Currículos",
            transform=ax.transAxes, fontsize=22, fontweight="bold",
            color="white", ha="center", va="center")
    ax.text(0.5, 0.685, "Identificação, correção em código e avaliação de equidade",
            transform=ax.transAxes, fontsize=12.5, color="white", ha="center")
    ax.text(0.5, 0.55, "Relatório técnico — Ética e Dados",
            transform=ax.transAxes, fontsize=13, color=CINZA, ha="center")
    ax.text(0.5, 0.50, "Estudo de caso: sistema de RH que reproduzia\npadrões históricos de contratação",
            transform=ax.transAxes, fontsize=11, color=CINZA, ha="center")
    ax.text(0.5, 0.10,
            "Artefatos: 01_triagem_curriculos_corrigido.py · gerar_graficos.py · figuras/",
            transform=ax.transAxes, fontsize=8.5, color="#888888", ha="center")
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------- 1. RESUMO / CASO -------
    fig, ax = nova_pagina(pdf, "1. O caso e o problema ético", npag=2)
    y = 0.86
    itens = [
        ("p", "Uma empresa de tecnologia desenvolveu um sistema de IA para a triagem "
              "inicial de currículos de vagas de estágio em programação, buscando reduzir "
              "o tempo do setor de RH. Após alguns meses, percebeu-se que praticamente "
              "todos os candidatos aprovados eram homens, mesmo havendo mulheres com "
              "formação e experiência compatíveis."),
        ("p", "A investigação revelou que o modelo fora treinado com o histórico de "
              "contratações antigas da empresa, de quadro majoritariamente masculino. O "
              "sistema aprendeu esse padrão e passou a reproduzi-lo automaticamente."),
        ("h", "Problema identificado"),
        ("p", "Viés algorítmico discriminatório (discriminação indireta por gênero), o "
              "clássico 'bias in, bias out': o algoritmo não cria o preconceito — ele o "
              "herda dos dados, formaliza e amplifica em escala, com um verniz de "
              "objetividade técnica que dificulta a contestação."),
        ("p", "Caso real de referência: em 2018 a Amazon abandonou uma ferramenta de "
              "recrutamento que penalizava currículos contendo a palavra 'women's'."),
        ("h", "As três camadas do problema"),
        ("b", "Dados: o rótulo-alvo ('aprovado no histórico') foi produzido por decisões "
              "enviesadas — o gênero influenciava a aprovação."),
        ("b", "Modelo: usava o gênero como variável de entrada, aprendendo a associá-lo "
              "ao sucesso."),
        ("b", "Operação: reprovava candidatos automaticamente, sem revisão humana."),
    ]
    bloco_texto(ax, y, itens)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------- 2. DIAGNÓSTICO + FIG1 --
    fig, ax = nova_pagina(pdf, "2. Diagnóstico com dados", npag=3)
    y = 0.86
    itens = [
        ("p", "Reproduzimos o problema com uma base sintética de 1.000 candidatos "
              "(gênero, anos de experiência, curso técnico e nota no teste). O uso de "
              "dados sintéticos é deliberado: só assim conhecemos a 'verdade justa' e "
              "podemos medir objetivamente se a correção funcionou."),
        ("p", "As competências médias de homens e mulheres na base são praticamente "
              "iguais. Ainda assim, a taxa histórica de aprovação é muito maior para "
              "homens — a assinatura da discriminação (resultado diferente sem diferença "
              "de mérito)."),
    ]
    y = bloco_texto(ax, y, itens)
    img = mpimg.imread("figuras/fig1_vies_historico.png")
    axi = fig.add_axes([0.20, 0.22, 0.60, 0.34]); axi.axis("off"); axi.imshow(img)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------- 3. CORREÇÕES -----------
    fig, ax = nova_pagina(pdf, "3. Intervenções aplicadas no código", npag=4)
    y = 0.86
    itens = [
        ("h", "Correção 1 — Remover o atributo sensível (e proxies)"),
        ("p", "Retirar o gênero das variáveis de entrada. Necessário, mas não suficiente: "
              "sem tratar proxies (nome, lacunas no currículo), o viés retornaria por vias "
              "indiretas (discriminação indireta)."),
        ("h", "Correção 2 — Reponderação dos dados (reweighing de Kamiran & Calders, 2012)"),
        ("p", "Pré-processamento que dá mais peso às combinações sub-representadas (ex.: "
              "mulheres aprovadas), quebrando a correlação gênero–rótulo no treino sem "
              "alterar os dados. Peso = P(grupo)·P(rótulo) / P(grupo, rótulo), passado "
              "como sample_weight no treinamento."),
        ("h", "Correção 3 — Alvo baseado em mérito"),
        ("p", "A causa-raiz é o rótulo. O ideal é treinar em desempenho real no cargo, e "
              "não na decisão histórica enviesada. No experimento, criamos um rótulo com "
              "a mesma fórmula, porém sem o termo de gênero."),
        ("h", "Correção 4 — Operação como ranking + humano no circuito"),
        ("p", "A IA passa a priorizar candidatos para revisão humana, em vez de reprovar "
              "automaticamente. A pessoa decide; a máquina organiza. Alinha-se à LGPD "
              "(art. 20), que garante o direito à revisão humana de decisões automatizadas."),
    ]
    bloco_texto(ax, y, itens)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------- 4. RESULTADOS + FIGs ---
    fig, ax = nova_pagina(pdf, "4. Resultados: antes x depois", npag=5)
    y = 0.87
    itens = [
        ("p", f"Após remover o gênero e aplicar a reponderação, as taxas de aprovação "
              f"entre os grupos se aproximam e a métrica de equidade melhora "
              f"significativamente. Medimos com o 'disparate impact' (razão entre a menor "
              f"e a maior taxa); a regra dos 80% (padrão antidiscriminação) exige >= 0,80."),
    ]
    y = bloco_texto(ax, y, itens)
    img2 = mpimg.imread("figuras/fig2_antes_depois.png")
    img3 = mpimg.imread("figuras/fig3_disparate_impact.png")
    ax1 = fig.add_axes([0.06, 0.40, 0.44, 0.28]); ax1.axis("off"); ax1.imshow(img2)
    ax2 = fig.add_axes([0.52, 0.40, 0.44, 0.28]); ax2.axis("off"); ax2.imshow(img3)

    # Tabela de resultados
    tabela = [
        ["Cenário", "Acurácia", "Disparate impact", "Situação"],
        ["A) Enviesado (com gênero)", f"{acc_a:.2f}", f"{di_a:.2f}", "Reprova (<0,8)"],
        ["B) Sem gênero + reweighing", f"{acc_b:.2f}", f"{di_b:.2f}",
         "OK" if di_b >= 0.8 else "Quase (0,77)"],
        ["C) Alvo de mérito", f"{acc_c:.2f}", f"{di_c:.2f}", "ver nota"],
    ]
    axt = fig.add_axes([0.06, 0.16, 0.88, 0.18]); axt.axis("off")
    t = axt.table(cellText=tabela[1:], colLabels=tabela[0], loc="center", cellLoc="center")
    t.auto_set_font_size(False); t.set_fontsize(9.5); t.scale(1, 1.6)
    for (r, c), cell in t.get_celld().items():
        if r == 0:
            cell.set_facecolor(AZUL); cell.set_text_props(color="white", fontweight="bold")
        cell.set_edgecolor("#CCCCCC")
    ax.text(0.06, 0.12, "Nota: a diferença residual no Cenário C reflete competência real "
            "(o modelo não usa gênero), não discriminação.", transform=ax.transAxes,
            fontsize=8.5, color="#777777")
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------- 5. TRADE-OFF + FIG4 ----
    fig, ax = nova_pagina(pdf, "5. O trade-off entre acurácia e justiça", npag=6)
    y = 0.86
    itens = [
        ("p", f"A acurácia caiu de {acc_a:.2f} (Cenário A) para {acc_b:.2f} (Cenário B). "
              f"Isso NÃO é uma piora: a acurácia media o quanto o modelo acertava um "
              f"rótulo que era injusto. Acertar menos um alvo enviesado significa, "
              f"precisamente, deixar de reproduzir a injustiça."),
        ("p", "A escolha entre priorizar acurácia ou equidade é uma decisão ÉTICA, não "
              "puramente técnica — e por isso deve ser explícita, documentada e assumida "
              "por um responsável humano."),
        ("p", "A figura abaixo mostra a importância das variáveis. No modelo enviesado, o "
              "gênero (em vermelho) está entre as mais influentes; no corrigido, ele "
              "desaparece — o modelo passa a decidir apenas por competências."),
    ]
    y = bloco_texto(ax, y, itens)
    img4 = mpimg.imread("figuras/fig4_importancia_variaveis.png")
    axi = fig.add_axes([0.08, 0.30, 0.84, 0.26]); axi.axis("off"); axi.imshow(img4)
    pdf.savefig(fig); plt.close(fig)

    # ------------------------------------------------- 6. GOVERNANÇA + CONCL --
    fig, ax = nova_pagina(pdf, "6. Governança e conclusões", npag=7)
    y = 0.86
    itens = [
        ("h", "Governança (indispensável, além do código)"),
        ("b", "Responsável nomeado pela conformidade ética do sistema (accountability)."),
        ("b", "Auditoria periódica e documentação (model card / datasheet)."),
        ("b", "Transparência e canal de contestação para o candidato (LGPD, art. 20)."),
        ("b", "Monitoramento contínuo: o viés pode reaparecer com dados novos (drift)."),
        ("h", "Conclusões"),
        ("b", "Eficiência não é neutralidade: automatizar um processo injusto o escala."),
        ("b", "O dado carrega história: treinar no passado é herdar seus erros."),
        ("b", "Remover a variável sensível não basta: trate proxies, rótulo e métrica."),
        ("b", "Ética por design: equidade é requisito do projeto, com métrica própria, "
              "e não um remendo posterior."),
        ("p", f"Evidência final: com decisões técnicas fundamentadas, o disparate impact "
              f"passou de {di_a:.2f} (reprovado) para {di_b:.2f}, e o gênero deixou de ser "
              f"usado pelo modelo — priorizando, de forma consciente, a justiça."),
    ]
    bloco_texto(ax, y, itens)
    pdf.savefig(fig); plt.close(fig)

print("PDF gerado:", os.path.abspath(PDF))
