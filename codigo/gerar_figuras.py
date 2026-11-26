"""
Gera as figuras e as tabelas de resumo do artigo a partir dos CSVs em resultados/.

Uso: python3 gerar_figuras.py
"""

import json
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIR_RES = os.path.join(RAIZ, "resultados")
DIR_FIG = os.path.join(DIR_RES, "figuras")
os.makedirs(DIR_FIG, exist_ok=True)

# cores (paleta validada para daltonismo; azul, laranja e verde-água)
AZUL, LARANJA, AGUA = "#2a78d6", "#eb6834", "#1baf7a"
TINTA, TINTA2, CINZA, GRADE = "#0b0b0b", "#52514e", "#898781", "#e1e0d9"
AZUIS = ["#cde2fb", "#9ec5f4", "#6da7ec", "#3987e5", "#256abf", "#184f95", "#0d366b"]

plt.rcParams.update({
    "font.size": 9, "axes.titlesize": 10, "axes.labelsize": 9, "legend.fontsize": 8,
    "xtick.labelsize": 8, "ytick.labelsize": 8, "axes.edgecolor": CINZA, "axes.labelcolor": TINTA2,
    "xtick.color": TINTA2, "ytick.color": TINTA2, "text.color": TINTA, "axes.spines.top": False,
    "axes.spines.right": False, "figure.dpi": 150, "savefig.dpi": 300, "savefig.bbox": "tight",
})

# F1 macro e acurácia reportados por Lage-Freitas et al. (2022), Tabelas 4, 5 e 6
ARTIGO = {
    1: {"Gaussian NB": (0.4772, 0.5451), "Árvore de decisão": (0.6260, 0.7203), "SVM (RBF)": (0.6838, 0.7601),
        "Random Forest (prof. máx. 5, como no artigo)": (0.2948, 0.6122), "XGBoost": (0.7015, 0.7702),
        "BERT-Imbau (no artigo)": (0.7342, 0.7342)},
    2: {"Gaussian NB": (0.5458, 0.5457), "Árvore de decisão": (0.6315, 0.6323), "SVM (RBF)": (0.6972, 0.6977),
        "Random Forest (prof. máx. 5, como no artigo)": (0.6064, 0.6251), "XGBoost": (0.7154, 0.7161),
        "BERT-Imbau (no artigo)": (0.6278, 0.6278)},
    3: {"Gaussian NB": (0.6028, 0.6055), "Árvore de decisão": (0.7495, 0.7606), "SVM (RBF)": (0.7911, 0.8051),
        "Random Forest (prof. máx. 5, como no artigo)": (0.4874, 0.6419), "XGBoost": (0.8022, 0.8135),
        "BERT-Imbau (no artigo)": (0.7830, 0.7830)},
}
NOME_CURTO = {
    "Classe majoritária": "Classe majoritária", "Gaussian NB": "Gaussian NB", "Árvore de decisão": "Árvore de decisão",
    "SVM (RBF)": "SVM (RBF)", "Random Forest (prof. máx. 5, como no artigo)": "Random Forest (prof. ≤ 5)",
    "Random Forest (sem limite de profundidade)": "Random Forest (sem limite)", "XGBoost": "XGBoost",
    "Regressão logística": "Regressão logística", "MLP (1 camada oculta)": "MLP (1 camada oculta)",
}


def fmt(m, s=None):
    return f"{m:.3f}".replace(".", ",") + ("" if s is None else " ± " + f"{s:.3f}".replace(".", ","))


def salvar(fig, nome):
    for ext in ("png", "pdf"):
        fig.savefig(os.path.join(DIR_FIG, f"{nome}.{ext}"))
    plt.close(fig)
    print("figura:", nome)


def fig_mascaramento(res):
    """F1 macro por modelo no cenário 1, texto original contra texto mascarado."""
    d = res[res.cenario == 1].pivot(index="modelo", columns="versao", values="f1_macro_media")
    dp = res[res.cenario == 1].pivot(index="modelo", columns="versao", values="f1_macro_dp")
    d = d.sort_values("original")
    y = np.arange(len(d))
    h = 0.38
    fig, ax = plt.subplots(figsize=(6.3, 3.6))
    ax.barh(y + h / 2, d["original"], h, color=AZUL, label="texto original", xerr=dp.loc[d.index, "original"],
            error_kw={"ecolor": TINTA2, "elinewidth": 0.8, "capsize": 2})
    ax.barh(y - h / 2, d["mascarado"], h, color=LARANJA, label="texto mascarado", xerr=dp.loc[d.index, "mascarado"],
            error_kw={"ecolor": TINTA2, "elinewidth": 0.8, "capsize": 2})
    for i, m in enumerate(d.index):
        ax.text(d.loc[m, "original"] + 0.03, i + h / 2, fmt(d.loc[m, "original"]), va="center", fontsize=7, color=TINTA)
        ax.text(d.loc[m, "mascarado"] + 0.03, i - h / 2, fmt(d.loc[m, "mascarado"]), va="center", fontsize=7, color=TINTA2)
        if m in ARTIGO[1]:
            ax.plot([ARTIGO[1][m][0]], [i + h / 2], marker="|", color=TINTA, markersize=9, mew=1.5)
    ax.plot([], [], marker="|", color=TINTA, linestyle="none", markersize=9, mew=1.5, label="F1 do artigo âncora")
    ax.set_yticks(y)
    ax.set_yticklabels([NOME_CURTO.get(m, m) for m in d.index])
    ax.set_xlim(0, 0.9)
    ax.set_xlabel("F1 macro (média de 5 folds)")
    ax.xaxis.grid(True, color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    salvar(fig, "fig_mascaramento_cenario1")


def fig_curva(curva):
    """F1 macro em função do tamanho do treino."""
    fig, ax = plt.subplots(figsize=(6.3, 3.3))
    cores = {"Regressão logística": AZUL, "SVM (RBF)": LARANJA, "Random Forest (sem limite de profundidade)": AGUA, "XGBoost": AGUA}
    for nome, g in curva.groupby("modelo", sort=False):
        g = g.sort_values("n_treino")
        c = cores.get(nome, CINZA)
        ax.fill_between(g.n_treino, g.f1_macro_media - g.f1_macro_dp, g.f1_macro_media + g.f1_macro_dp, color=c, alpha=0.15, linewidth=0)
        ax.plot(g.n_treino, g.f1_macro_media, color=c, linewidth=2, marker="o", markersize=4, label=NOME_CURTO.get(nome, nome))
    ax.axhline(0.2493, color=CINZA, linestyle="--", linewidth=1)
    ax.text(curva.n_treino.min(), 0.26, "classe majoritária", color=CINZA, fontsize=7)
    ax.set_xlabel("número de ementas usadas no treino")
    ax.set_ylabel("F1 macro (cenário 1, 3 classes)")
    ax.set_xlim(0, curva.n_treino.max() * 1.05)
    ax.set_ylim(0.2, 0.75)
    ax.yaxis.grid(True, color=GRADE, linewidth=0.6)
    ax.set_axisbelow(True)
    ax.legend(loc="lower right", frameon=False)
    salvar(fig, "fig_curva_aprendizado")


def fig_confusao(conf, nome_modelo, versao="original"):
    chave = f"cenario1_{versao}_{nome_modelo}"
    if chave not in conf:
        print("sem matriz para", chave)
        return
    m = np.array(conf[chave]["matriz"])
    classes = conf[chave]["classes"]
    pt = {"no": "não provido", "partial": "parcial", "yes": "provido"}
    rot = [pt.get(c, c) for c in classes]
    perc = m / m.sum(axis=1, keepdims=True)
    fig, ax = plt.subplots(figsize=(3.6, 3.2))
    cmap = matplotlib.colors.LinearSegmentedColormap.from_list("azuis", ["#ffffff"] + AZUIS)
    ax.imshow(perc, cmap=cmap, vmin=0, vmax=1)
    for i in range(len(classes)):
        for j in range(len(classes)):
            cor = "#ffffff" if perc[i, j] > 0.55 else TINTA
            ax.text(j, i, f"{m[i, j]}\n({100 * perc[i, j]:.0f}%)", ha="center", va="center", fontsize=8, color=cor)
    ax.set_xticks(range(len(classes)), rot)
    ax.set_yticks(range(len(classes)), rot)
    ax.set_xlabel("previsto")
    ax.set_ylabel("real")
    ax.spines[:].set_visible(False)
    ax.tick_params(length=0)
    salvar(fig, f"fig_confusao_{versao}_" + nome_modelo.split(" ")[0].lower().replace("á", "a"))


def tabelas_resumo(res, temporal, curva, preproc, expr, termos):
    """Tabelas em Markdown para consulta na hora de escrever."""
    linhas = ["# Tabelas de resumo (geradas automaticamente)\n"]
    for cen in (1, 2, 3):
        r = res[(res.cenario == cen) & (res.versao == "original")].set_index("modelo")
        linhas.append(f"\n## Cenário {cen}: nosso resultado contra o artigo (F1 macro / acurácia)\n")
        linhas.append("| Modelo | F1 nosso | F1 artigo | Acc nossa | Acc artigo |\n|---|---|---|---|---|")
        for m in r.index:
            a = ARTIGO[cen].get(m)
            linhas.append(f"| {m} | {fmt(r.loc[m, 'f1_macro_media'], r.loc[m, 'f1_macro_dp'])} | "
                          f"{fmt(a[0]) if a else '-'} | {fmt(r.loc[m, 'acuracia_media'], r.loc[m, 'acuracia_dp'])} | {fmt(a[1]) if a else '-'} |")
        b = ARTIGO[cen]["BERT-Imbau (no artigo)"]
        linhas.append(f"| BERT-Imbau (só no artigo) | - | {fmt(b[0])} | - | {fmt(b[1])} |")
    for cen in (1, 3):
        linhas.append(f"\n## Cenário {cen}: efeito do mascaramento (F1 macro)\n")
        o = res[(res.cenario == cen) & (res.versao == "original")].set_index("modelo")
        k = res[(res.cenario == cen) & (res.versao == "mascarado")].set_index("modelo")
        linhas.append("| Modelo | original | mascarado | queda (pontos) |\n|---|---|---|---|")
        for m in o.index:
            if m in k.index:
                q = 100 * (o.loc[m, "f1_macro_media"] - k.loc[m, "f1_macro_media"])
                linhas.append(f"| {m} | {fmt(o.loc[m, 'f1_macro_media'])} | {fmt(k.loc[m, 'f1_macro_media'])} | {q:.1f} |".replace(".", ","))
    linhas.append("\n## Validação temporal (treino nos 80% mais antigos, teste nos 20% mais recentes)\n")
    linhas.append(temporal.to_markdown(index=False))
    linhas.append("\n## Curva de aprendizado\n")
    linhas.append(curva.to_markdown(index=False))
    linhas.append("\n## Pré-processamento (regressão logística, cenário 1)\n")
    linhas.append(preproc.to_markdown(index=False))
    linhas.append("\n## Expressões que antecipam o resultado\n")
    linhas.append(expr.to_markdown(index=False))
    linhas.append("\n## Termos de maior peso (regressão logística)\n")
    for (versao, classe), g in termos.groupby(["versao", "classe"], sort=False):
        linhas.append(f"\n**{versao}, classe {classe}:** " + ", ".join(g.sort_values("posicao").termo.head(15)))
    with open(os.path.join(DIR_RES, "tabelas_resumo.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(linhas) + "\n")
    print("tabelas_resumo.md gerado")


def main():
    res = pd.read_csv(os.path.join(DIR_RES, "resultados_cenarios.csv"))
    curva = pd.read_csv(os.path.join(DIR_RES, "curva_aprendizado.csv"))
    temporal = pd.read_csv(os.path.join(DIR_RES, "validacao_temporal.csv"))
    preproc = pd.read_csv(os.path.join(DIR_RES, "preprocessamento.csv"))
    expr = pd.read_csv(os.path.join(DIR_RES, "expressoes_resultado.csv"))
    termos = pd.read_csv(os.path.join(DIR_RES, "termos_mais_importantes.csv"))
    with open(os.path.join(DIR_RES, "matrizes_confusao.json"), encoding="utf-8") as f:
        conf = json.load(f)

    fig_mascaramento(res)
    fig_curva(curva)
    melhor = res[(res.cenario == 1) & (res.versao == "original") & (res.modelo != "Classe majoritária")] \
        .sort_values("f1_macro_media", ascending=False).iloc[0].modelo
    print("melhor modelo no cenário 1:", melhor)
    fig_confusao(conf, melhor, "original")
    fig_confusao(conf, melhor, "mascarado")
    tabelas_resumo(res, temporal, curva, preproc, expr, termos)


if __name__ == "__main__":
    main()
