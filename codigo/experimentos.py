"""
Experimentos do artigo final de Tópicos em Aprendizagem de Máquina (UTFPR, 2026/2).

Replicação de Lage-Freitas et al. (2022), "Predicting Brazilian Court Decisions",
com a base pública de ementas do TJ-AL disponibilizada pelos autores, mais três
coisas que o artigo não faz:
  1. linha de base da classe majoritária;
  2. teste de vazamento de rótulo, mascarando expressões que antecipam o resultado;
  3. curva de aprendizado (quanto dado é preciso) e validação temporal.

Tudo roda em CPU. Na máquina usada (4 núcleos, 19 GB, sem GPU) o script completo
leva em torno de uma hora. Use --rapido para um teste de fumaça.

Uso:
    python3 experimentos.py            # roda tudo
    python3 experimentos.py --rapido   # poucos modelos, 2 folds, só para testar
    python3 experimentos.py --etapas replicacao mascaramento curva temporal preproc
"""

import argparse
import json
import os
import platform
import re
import sys
import time
import warnings

import numpy as np
import pandas as pd
from unidecode import unidecode

import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from nltk.stem import RSLPStemmer

from sklearn.base import clone
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, confusion_matrix, f1_score,
                             precision_score, recall_score)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neural_network import MLPClassifier
from sklearn.preprocessing import LabelEncoder
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier
from xgboost import XGBClassifier

warnings.filterwarnings("ignore")

SEED = 42
N_JOBS = 4
RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
ARQ_DADOS = os.path.join(RAIZ, "dados", "brutos", "dataset_tjal_lage2022.csv")
DIR_RES = os.path.join(RAIZ, "resultados")
DIR_PROC = os.path.join(RAIZ, "dados", "processados")
os.makedirs(DIR_RES, exist_ok=True)
os.makedirs(DIR_PROC, exist_ok=True)

for pacote in ("stopwords", "rslp"):
    try:
        nltk.data.find(f"corpora/{pacote}" if pacote == "stopwords" else f"stemmers/{pacote}")
    except LookupError:
        nltk.download(pacote, quiet=True)

STOPWORDS_PT = set(stopwords.words("portuguese"))
PORTER = PorterStemmer()
RSLP = RSLPStemmer()

ROTULOS = ["no", "partial", "yes"]
ROTULOS_PT = {"no": "não provido", "partial": "parcialmente provido", "yes": "provido"}


def log(msg):
    print(time.strftime("[%H:%M:%S] ") + msg, flush=True)


# ---------------------------------------------------------------------------
# 1. Dados
# ---------------------------------------------------------------------------

def carregar_dados():
    """Repete a filtragem do código dos autores. Deve dar 4.043 registros."""
    df = pd.read_csv(ARQ_DADOS, sep="<=>", engine="python", encoding="utf-8", header=0)
    n0 = len(df)
    df = df.dropna(subset=["decision_description", "decision_label"])
    df = df.drop_duplicates(subset=["process_number"])
    df = df.drop_duplicates(subset=["decision_description"])
    df = df[~df["decision_label"].isin(["conflito-competencia", "prejudicada", "not-cognized"])]
    df = df[~df["decision_description"].isin(["-1", "-2"])]
    df = df[~df["decision_label"].isin(["-1", "-2"])]
    df = df.reset_index(drop=True)

    datas = df["publish_date"].astype(str).str.extract(r"(\d{2}/\d{2}/\d{4})")[0]
    df["data_publicacao"] = pd.to_datetime(datas, format="%d/%m/%Y", errors="coerce")
    log(f"dados: {n0} linhas brutas -> {len(df)} após a filtragem dos autores")
    log("rótulos: " + str(df["decision_label"].value_counts().to_dict()))
    return df


# ---------------------------------------------------------------------------
# 2. Pré-processamento (igual ao dos autores) e mascaramento
# ---------------------------------------------------------------------------

def preprocessar(texto, stemmer="porter"):
    """Minúsculas, tira pontos, tira acentos, tira stopwords e aplica o stemmer.

    Os autores usaram o PorterStemmer do NLTK, que é um stemmer para inglês.
    Mantivemos isso na replicação e testamos o RSLP (português) à parte.
    """
    t = str(texto).lower().replace(".", "")
    t = unidecode(t)
    saida = []
    for palavra in t.split():
        if palavra in STOPWORDS_PT:
            continue
        if stemmer == "porter":
            palavra = PORTER.stem(palavra)
        elif stemmer == "rslp":
            palavra = RSLP.stem(palavra)
        saida.append(palavra)
    return " ".join(saida)


# Expressões que só fazem sentido depois do julgamento. Elas aparecem na parte da
# ementa que os autores chamaram de "descrição do caso" e entregam o resultado.
# A lista foi montada lendo exemplos da base e completada com a experiência de
# quem lê acórdão todo dia.
EXPRESSOES_RESULTADO = [
    r"recursos? (conhecid[oa]s? e )?(n[aã]o[- ])?(provid[oa]s?|desprovid[oa]s?|improvid[oa]s?)",
    r"\b(n[aã]o[- ])?(des|im)?provid[oa]s?\b",
    r"\b(des|im)?provimento\b",
    r"nega(do|r|-se|ndo)?[- ]provimento",
    r"nego provimento",
    r"(d[aá]-se|dou|dar) (parcial )?provimento",
    r"parcial(mente)? (provid|provimento)",
    r"senten[cç]a (mantida|reformada|confirmada|anulada|cassada|modificada|alterada)",
    r"(manuten[cç][aã]o|reforma|confirma[cç][aã]o|anula[cç][aã]o|modifica[cç][aã]o|altera[cç][aã]o) (da|do) (senten[cç]a|decis[aã]o|decisum|julgado|ac[oó]rd[aã]o)",
    r"mant[eé]m-se a (senten[cç]a|decis[aã]o)",
    r"reforma-se a (senten[cç]a|decis[aã]o)",
    r"(mantida|reformada) a (senten[cç]a|decis[aã]o)",
    r"(decis[aã]o|decisum|julgado|ac[oó]rd[aã]o) (mantid[oa]|reformad[oa]|confirmad[oa])",
    r"senten[cç]a que (se mant[eé]m|merece|n[aã]o merece)",
    r"(n[aã]o )?merece (reforma|prosperar|acolhimento|provimento|guarida|ser (mantida|reformada))",
    r"(deve|h[aá] de|devendo) ser (mantida|reformada|confirmada)",
    r"recursos? (conhecid[oa]s? e )?(rejeitad[oa]s?|acolhid[oa]s?|desacolhid[oa]s?)",
    r"embargos (conhecidos e )?(rejeitados|acolhidos|desacolhidos)",
    r"ordem (conhecida e )?(denegada|concedida)",
    r"(denega[cç][aã]o|concess[aã]o) da ordem",
]
REGEX_RESULTADO = re.compile("|".join(f"(?:{p})" for p in EXPRESSOES_RESULTADO), flags=re.IGNORECASE)


def mascarar(texto):
    """Remove do texto as expressões da lista acima."""
    return REGEX_RESULTADO.sub(" ", str(texto))


def tabela_expressoes(df):
    """Para o artigo: com que frequência cada expressão aparece e qual rótulo vem junto."""
    desc = df["decision_description"].str.lower()
    nomes = {
        "sentença mantida / manutenção da sentença": r"senten[cç]a mantida|mantida a senten[cç]a|manuten[cç][aã]o da senten[cç]a|mant[eé]m-se a senten[cç]a",
        "sentença reformada / reforma da sentença": r"senten[cç]a reformada|reforma da senten[cç]a|reformada a senten[cç]a|reforma-se a senten[cç]a",
        "não provido / desprovido / improvido": r"n[aã]o provid|desprovid|improvid|nega(do|r|-se)? provimento|nego provimento",
        "provido (qualquer forma)": r"\bprovid[oa]s?\b",
        "parcialmente provido / parcial provimento": r"parcial(mente)? provi",
        "recurso conhecido": r"recurso conhecid",
        "merece / não merece reforma": r"merece reforma|merece prosperar|merece acolhimento",
        "qualquer expressão da lista": None,
    }
    linhas = []
    for nome, pat in nomes.items():
        if pat is None:
            m = desc.apply(lambda t: bool(REGEX_RESULTADO.search(t)))
        else:
            m = desc.str.contains(pat, regex=True)
        sub = df.loc[m, "decision_label"].value_counts(normalize=True)
        linhas.append({
            "expressao": nome,
            "documentos": int(m.sum()),
            "pct_base": round(100 * m.mean(), 1),
            "pct_nao_provido": round(100 * sub.get("no", 0), 1),
            "pct_parcial": round(100 * sub.get("partial", 0), 1),
            "pct_provido": round(100 * sub.get("yes", 0), 1),
        })
    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(DIR_RES, "expressoes_resultado.csv"), index=False)
    return tab


# ---------------------------------------------------------------------------
# 3. Cenários (Tabela 3 do artigo)
# ---------------------------------------------------------------------------

def montar_cenario(df, cenario, coluna_texto):
    """Devolve X (textos já pré-processados) e y (rótulos em texto)."""
    d = df.copy()
    if cenario == 2:
        # balanceado: reduz "no" para o tamanho de "partial" (866), como os autores
        n_parcial = (d["decision_label"] == "partial").sum()
        idx_no = d.index[d["decision_label"] == "no"]
        rng = np.random.RandomState(SEED)
        manter = rng.choice(idx_no, size=n_parcial, replace=False)
        d = d[(d["decision_label"] != "no") | d.index.isin(manter)]
    elif cenario == 3:
        d["decision_label"] = d["decision_label"].replace({"partial": "yes"})
    d = d.reset_index(drop=True)
    return d[coluna_texto].values, d["decision_label"].values, d


# ---------------------------------------------------------------------------
# 4. Modelos
# ---------------------------------------------------------------------------

def definir_modelos(rapido=False):
    """Modelos do artigo âncora mais regressão logística, MLP e a linha de base.

    As grades são versões reduzidas das usadas pelos autores (mesmas faixas,
    menos valores) para caber no tempo de uma máquina sem GPU.
    """
    modelos = {
        "Classe majoritária": (DummyClassifier(strategy="most_frequent"), {}),
        "Gaussian NB": (GaussianNB(), {}),
        "Árvore de decisão": (
            DecisionTreeClassifier(random_state=SEED),
            {"max_depth": [5, 9, 13, 19, None], "min_samples_split": [10, 30]},
        ),
        "SVM (RBF)": (
            SVC(kernel="rbf", random_state=SEED),
            {"C": [1, 10], "gamma": [0.1, 1, "scale"]},
        ),
        "Random Forest (prof. máx. 5, como no artigo)": (
            RandomForestClassifier(n_estimators=300, random_state=SEED, n_jobs=N_JOBS),
            {"max_depth": [3, 5]},
        ),
        "Random Forest (sem limite de profundidade)": (
            RandomForestClassifier(n_estimators=300, max_depth=None, random_state=SEED, n_jobs=N_JOBS),
            {"min_samples_leaf": [1, 2]},
        ),
        "XGBoost": (
            XGBClassifier(n_estimators=300, tree_method="hist", random_state=SEED,
                          n_jobs=N_JOBS, eval_metric="mlogloss"),
            {"learning_rate": [0.1, 0.3], "max_depth": [3, 6]},
        ),
        "Regressão logística": (
            LogisticRegression(max_iter=3000, random_state=SEED),
            {"C": [1, 10], "class_weight": [None, "balanced"]},
        ),
        "MLP (1 camada oculta)": (
            MLPClassifier(hidden_layer_sizes=(128,), early_stopping=True, max_iter=200,
                          random_state=SEED),
            {"alpha": [1e-4, 1e-2]},
        ),
    }
    if rapido:
        modelos = {k: modelos[k] for k in ["Classe majoritária", "Regressão logística", "XGBoost"]}
        modelos["XGBoost"] = (modelos["XGBoost"][0].set_params(n_estimators=50), {"max_depth": [3]})
    return modelos


DENSOS = {"Gaussian NB"}  # modelos que precisam de matriz densa


def ajustar_hiperparametros(nome, modelo, grade, X, y, rapido=False):
    """Grid search com validação cruzada de 3 folds e F1 macro, no conjunto todo.

    Foi o que os autores fizeram (grid search sobre a base e depois a validação
    cruzada de 5 folds). Deixamos registrado que isso é um pouco otimista.
    """
    if not grade:
        return modelo, {}
    cv = StratifiedKFold(n_splits=2 if rapido else 3, shuffle=True, random_state=SEED)
    n_jobs = 1 if nome in ("XGBoost",) or "Random Forest" in nome else N_JOBS
    gs = GridSearchCV(modelo, grade, cv=cv, scoring="f1_macro", n_jobs=n_jobs)
    Xd = X.toarray() if nome in DENSOS else X
    gs.fit(Xd, y)
    return gs.best_estimator_, gs.best_params_


def avaliar_cv(nome, modelo, textos, y, n_folds=5, guardar_confusao=False):
    """Validação cruzada estratificada. O TF-IDF é ajustado só no treino de cada fold."""
    skf = StratifiedKFold(n_splits=n_folds, shuffle=True, random_state=SEED)
    le = LabelEncoder().fit(ROTULOS if len(set(y)) == 3 else sorted(set(y)))
    y_cod = le.transform(y)
    metricas = {"f1_macro": [], "precisao_macro": [], "revocacao_macro": [], "acuracia": []}
    confusao = np.zeros((len(le.classes_), len(le.classes_)), dtype=int)
    for treino, teste in skf.split(textos, y_cod):
        vet = TfidfVectorizer()
        Xtr = vet.fit_transform(textos[treino])
        Xte = vet.transform(textos[teste])
        if nome in DENSOS:
            Xtr, Xte = Xtr.toarray(), Xte.toarray()
        modelo.fit(Xtr, y_cod[treino])
        pred = modelo.predict(Xte)
        metricas["f1_macro"].append(f1_score(y_cod[teste], pred, average="macro"))
        metricas["precisao_macro"].append(precision_score(y_cod[teste], pred, average="macro", zero_division=0))
        metricas["revocacao_macro"].append(recall_score(y_cod[teste], pred, average="macro"))
        metricas["acuracia"].append(accuracy_score(y_cod[teste], pred))
        confusao += confusion_matrix(y_cod[teste], pred, labels=range(len(le.classes_)))
    resumo = {k: (float(np.mean(v)), float(np.std(v))) for k, v in metricas.items()}
    return resumo, (confusao, list(le.classes_)) if guardar_confusao else None


def linha_resultado(cenario, versao, nome, params, resumo):
    linha = {"cenario": cenario, "versao": versao, "modelo": nome, "hiperparametros": json.dumps(params, default=str)}
    for k, (m, s) in resumo.items():
        linha[f"{k}_media"] = round(m, 4)
        linha[f"{k}_dp"] = round(s, 4)
    return linha


# ---------------------------------------------------------------------------
# 5. Etapas
# ---------------------------------------------------------------------------

def etapa_replicacao_e_mascaramento(df, etapas, rapido=False):
    """Cenários 1, 2 e 3 com o texto original e, para 1 e 3, com o texto mascarado."""
    n_folds = 2 if rapido else 5
    modelos = definir_modelos(rapido)
    arq_csv = os.path.join(DIR_RES, "resultados_cenarios.csv")
    arq_conf = os.path.join(DIR_RES, "matrizes_confusao.json")
    resultados, feitos, confusoes = [], {}, {}
    if not rapido and os.path.exists(arq_csv):
        # retoma uma execução interrompida: o que já está salvo não é refeito
        antigo = pd.read_csv(arq_csv)
        resultados = antigo.to_dict("records")
        feitos = {(int(r["cenario"]), r["versao"], r["modelo"]): json.loads(r["hiperparametros"]) for r in resultados}
        log(f"retomando execução: {len(feitos)} resultados já salvos")
    if not rapido and os.path.exists(arq_conf):
        with open(arq_conf, encoding="utf-8") as f:
            confusoes = json.load(f)
    melhores_params = {}

    def salvar():
        pd.DataFrame(resultados).to_csv(arq_csv, index=False)
        with open(arq_conf, "w", encoding="utf-8") as f:
            json.dump(confusoes, f, ensure_ascii=False, indent=1)

    cenarios = [1, 2, 3] if "replicacao" in etapas else []
    for cenario in cenarios:
        versoes = ["original"]
        if "mascaramento" in etapas and cenario in (1, 3):
            versoes.append("mascarado")
        for versao in versoes:
            coluna = "texto_proc" if versao == "original" else "texto_proc_mascarado"
            textos, y, _ = montar_cenario(df, cenario, coluna)
            log(f"cenário {cenario} ({versao}): {len(y)} textos, rótulos {pd.Series(y).value_counts().to_dict()}")
            X_all = None  # TF-IDF da base toda, só para o grid search, como os autores fizeram
            le = LabelEncoder().fit(ROTULOS if len(set(y)) == 3 else sorted(set(y)))
            y_cod = le.transform(y)
            for nome, (modelo, grade) in modelos.items():
                t0 = time.time()
                chave = (cenario, versao, nome)
                if versao == "original":
                    if chave in feitos:
                        params = feitos[chave]
                        melhor = clone(modelo).set_params(**params) if params else clone(modelo)
                    elif nome == "XGBoost" and (1, nome) in melhores_params:
                        # a busca em grade do XGBoost é a etapa mais cara (25 min no cenário 1),
                        # então nos cenários 2 e 3 reaproveitamos os hiperparâmetros do cenário 1.
                        # Um estimador novo é criado porque o objeto ajustado em 3 classes guarda
                        # o objetivo multiclasse e quebra no cenário binário.
                        _, params = melhores_params[(1, nome)]
                        melhor = clone(modelo).set_params(**params)
                    else:
                        if X_all is None:
                            X_all = TfidfVectorizer().fit_transform(textos)
                        melhor, params = ajustar_hiperparametros(nome, modelo, grade, X_all, y_cod, rapido)
                    melhores_params[(cenario, nome)] = (melhor, params)
                else:
                    # usa os mesmos hiperparâmetros do texto original para a comparação ser justa
                    melhor, params = melhores_params[(cenario, nome)]
                chave_conf = f"cenario{cenario}_{versao}_{nome}"
                precisa_conf = cenario in (1, 3) and chave_conf not in confusoes
                if chave in feitos and not precisa_conf:
                    log(f"  {nome:45s} já salvo, pulando {params}")
                    continue
                resumo, conf = avaliar_cv(nome, melhor, textos, y, n_folds, guardar_confusao=precisa_conf)
                resultados = [r for r in resultados
                              if not (int(r["cenario"]) == cenario and r["versao"] == versao and r["modelo"] == nome)]
                resultados.append(linha_resultado(cenario, versao, nome, params, resumo))
                if conf is not None:
                    confusoes[chave_conf] = {"classes": conf[1], "matriz": conf[0].tolist()}
                feitos[chave] = params
                salvar()
                log(f"  {nome:45s} F1 macro {resumo['f1_macro'][0]:.4f} ± {resumo['f1_macro'][1]:.4f}  "
                    f"acc {resumo['acuracia'][0]:.4f}  ({time.time() - t0:.0f}s) {params}")
    return pd.DataFrame(resultados), melhores_params


def etapa_termos_importantes(df):
    """Termos de maior peso na regressão logística, com e sem mascaramento (cenário 1)."""
    linhas = []
    for versao, coluna in [("original", "texto_proc"), ("mascarado", "texto_proc_mascarado")]:
        textos, y, _ = montar_cenario(df, 1, coluna)
        vet = TfidfVectorizer()
        X = vet.fit_transform(textos)
        le = LabelEncoder().fit(ROTULOS)
        lr = LogisticRegression(max_iter=3000, C=10, class_weight="balanced", random_state=SEED).fit(X, le.transform(y))
        vocab = np.array(vet.get_feature_names_out())
        for i, classe in enumerate(le.classes_):
            top = np.argsort(lr.coef_[i])[::-1][:15]
            for pos, j in enumerate(top, 1):
                linhas.append({"versao": versao, "classe": ROTULOS_PT[classe], "posicao": pos,
                               "termo": vocab[j], "peso": round(float(lr.coef_[i, j]), 3)})
    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(DIR_RES, "termos_mais_importantes.csv"), index=False)
    return tab


def etapa_curva_aprendizado(df, melhores_params, rapido=False):
    """Quanto dado é preciso? Treina com frações crescentes de cada fold de treino (cenário 1)."""
    fracoes = [0.05, 0.1, 0.2, 0.4, 0.6, 0.8, 1.0] if not rapido else [0.2, 1.0]
    # o XGBoost ficou de fora da curva porque cada ajuste leva minutos nesta máquina
    nomes = ["Regressão logística", "SVM (RBF)", "Random Forest (sem limite de profundidade)"] if not rapido else ["Regressão logística"]
    textos, y, _ = montar_cenario(df, 1, "texto_proc")
    le = LabelEncoder().fit(ROTULOS)
    y_cod = le.transform(y)
    skf = StratifiedKFold(n_splits=2 if rapido else 5, shuffle=True, random_state=SEED)
    linhas = []
    for nome in nomes:
        modelo = melhores_params[(1, nome)][0] if (1, nome) in melhores_params else definir_modelos(rapido)[nome][0]
        for frac in fracoes:
            f1s = []
            n_treino = None
            for k, (treino, teste) in enumerate(skf.split(textos, y_cod)):
                if frac < 1.0:
                    # amostra estratificada do fold de treino, mantendo a proporção das classes
                    treino, _ = train_test_split(treino, train_size=frac, stratify=y_cod[treino],
                                                 random_state=SEED + k)
                n_treino = len(treino)
                vet = TfidfVectorizer()
                Xtr = vet.fit_transform(textos[treino])
                Xte = vet.transform(textos[teste])
                modelo.fit(Xtr, y_cod[treino])
                f1s.append(f1_score(y_cod[teste], modelo.predict(Xte), average="macro"))
            linhas.append({"modelo": nome, "fracao_treino": frac, "n_treino": n_treino,
                           "f1_macro_media": round(float(np.mean(f1s)), 4), "f1_macro_dp": round(float(np.std(f1s)), 4)})
            log(f"  curva {nome:22s} fração {frac:.2f} (n={n_treino}) F1 macro {np.mean(f1s):.4f}")
    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(DIR_RES, "curva_aprendizado.csv"), index=False)
    return tab


def etapa_validacao_temporal(df, rapido=False):
    """Treina com os 80% mais antigos e testa nos 20% mais recentes (cenários 1 e 3).

    Aqui a busca em grade é refeita só dentro dos 80% mais antigos (3 folds), para que
    as decisões do teste não participem de nenhuma escolha. Nas tabelas principais
    seguimos o protocolo dos autores, mas essa etapa é nossa, então não há motivo
    para carregar o mesmo problema. No texto mascarado reutilizamos os hiperparâmetros
    escolhidos no texto original do mesmo cenário, como nas outras etapas.
    """
    modelos = definir_modelos(rapido)
    linhas = []
    for cenario in ([1, 3] if not rapido else [1]):
        params_cenario = {}
        for versao, coluna in [("original", "texto_proc"), ("mascarado", "texto_proc_mascarado")]:
            textos, y, d = montar_cenario(df, cenario, coluna)
            ordem = np.argsort(d["data_publicacao"].values, kind="stable")
            corte = int(0.8 * len(ordem))
            treino, teste = ordem[:corte], ordem[corte:]
            data_corte = pd.Timestamp(d["data_publicacao"].values[ordem[corte]]).date()
            le = LabelEncoder().fit(ROTULOS if len(set(y)) == 3 else sorted(set(y)))
            y_cod = le.transform(y)
            vet = TfidfVectorizer()
            Xtr, Xte = vet.fit_transform(textos[treino]), vet.transform(textos[teste])
            for nome, (base, grade) in modelos.items():
                t0 = time.time()
                if versao == "original":
                    _, params = ajustar_hiperparametros(nome, base, grade, Xtr, y_cod[treino], rapido)
                    params_cenario[nome] = params
                else:
                    params = params_cenario[nome]
                modelo = clone(base).set_params(**params) if params else clone(base)
                Xa, Xb = (Xtr.toarray(), Xte.toarray()) if nome in DENSOS else (Xtr, Xte)
                modelo.fit(Xa, y_cod[treino])
                pred = modelo.predict(Xb)
                linhas.append({"cenario": cenario, "versao": versao, "modelo": nome,
                               "n_treino": len(treino), "n_teste": len(teste), "data_corte": str(data_corte),
                               "f1_macro": round(f1_score(y_cod[teste], pred, average="macro"), 4),
                               "acuracia": round(accuracy_score(y_cod[teste], pred), 4),
                               "hiperparametros": json.dumps(params, default=str)})
                log(f"  temporal cen.{cenario} {versao:9s} {nome:45s} F1 {linhas[-1]['f1_macro']:.4f}  "
                    f"({time.time() - t0:.0f}s) {params}")
            dist_teste = pd.Series(y[teste]).value_counts(normalize=True).round(3).to_dict()
            log(f"  distribuição no teste temporal (cen.{cenario}): {dist_teste}")
    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(DIR_RES, "validacao_temporal.csv"), index=False)
    return tab


def etapa_preprocessamento(df, rapido=False):
    """Porter (como os autores) contra RSLP (português) contra sem stemmer, com regressão logística."""
    linhas = []
    lr = LogisticRegression(max_iter=3000, C=10, random_state=SEED)
    for nome, stemmer in [("Porter (inglês, como no artigo)", "porter"), ("RSLP (português)", "rslp"), ("sem stemmer", None)]:
        textos = np.array([preprocessar(t, stemmer) for t in df["decision_description"]])
        y = df["decision_label"].values
        resumo, _ = avaliar_cv("Regressão logística", lr, textos, y, 2 if rapido else 5)
        vocab = len(TfidfVectorizer().fit(textos).vocabulary_)
        linhas.append({"pre_processamento": nome, "vocabulario": vocab,
                       "f1_macro_media": round(resumo["f1_macro"][0], 4), "f1_macro_dp": round(resumo["f1_macro"][1], 4),
                       "acuracia_media": round(resumo["acuracia"][0], 4)})
        log(f"  preproc {nome:32s} vocab {vocab:6d} F1 macro {resumo['f1_macro'][0]:.4f}")
    tab = pd.DataFrame(linhas)
    tab.to_csv(os.path.join(DIR_RES, "preprocessamento.csv"), index=False)
    return tab


def estatisticas_base(df):
    palavras = df["decision_description"].str.split().str.len()
    est = {
        "n_documentos": int(len(df)),
        "rotulos": {ROTULOS_PT[k]: int(v) for k, v in df["decision_label"].value_counts().items()},
        "palavras_media": round(float(palavras.mean()), 1),
        "palavras_mediana": int(palavras.median()),
        "palavras_p90": int(palavras.quantile(0.9)),
        "palavras_max": int(palavras.max()),
        "data_min": str(df["data_publicacao"].min().date()),
        "data_max": str(df["data_publicacao"].max().date()),
        "orgaos_julgadores": df["orgao_julgador"].value_counts().to_dict(),
        "vocabulario_tfidf": int(len(TfidfVectorizer().fit(df["texto_proc"]).vocabulary_)),
        "documentos_com_expressao_resultado": int(df["decision_description"].str.lower().apply(lambda t: bool(REGEX_RESULTADO.search(t))).sum()),
        "ambiente": {
            "python": platform.python_version(), "sistema": platform.platform(),
            "cpus": os.cpu_count(),
            "sklearn": __import__("sklearn").__version__, "xgboost": __import__("xgboost").__version__,
            "nltk": nltk.__version__,
        },
    }
    with open(os.path.join(DIR_RES, "estatisticas_base.json"), "w", encoding="utf-8") as f:
        json.dump(est, f, ensure_ascii=False, indent=1)
    return est


# ---------------------------------------------------------------------------
# 6. Principal
# ---------------------------------------------------------------------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--rapido", action="store_true", help="teste de fumaça")
    ap.add_argument("--etapas", nargs="*", default=["replicacao", "mascaramento", "termos", "curva", "temporal", "preproc"])
    args = ap.parse_args()
    inicio = time.time()

    df = carregar_dados()
    log("pré-processando textos (Porter, como os autores)")
    df["texto_proc"] = [preprocessar(t, "porter") for t in df["decision_description"]]
    df["texto_mascarado"] = [mascarar(t) for t in df["decision_description"]]
    df["texto_proc_mascarado"] = [preprocessar(t, "porter") for t in df["texto_mascarado"]]
    df[["process_number", "orgao_julgador", "data_publicacao", "decision_label",
        "decision_description", "texto_mascarado"]].to_csv(os.path.join(DIR_PROC, "base_filtrada_4043.csv"), index=False)

    estatisticas_base(df)
    tabela_expressoes(df)
    n_afetados = (df["texto_mascarado"] != df["decision_description"]).sum()
    log(f"mascaramento alterou {n_afetados} de {len(df)} textos ({100 * n_afetados / len(df):.1f}%)")

    melhores = {}
    if "replicacao" in args.etapas:
        _, melhores = etapa_replicacao_e_mascaramento(df, args.etapas, args.rapido)
    if "termos" in args.etapas:
        etapa_termos_importantes(df)
    if "curva" in args.etapas:
        etapa_curva_aprendizado(df, melhores, args.rapido)
    if "temporal" in args.etapas:
        etapa_validacao_temporal(df, args.rapido)
    if "preproc" in args.etapas:
        etapa_preprocessamento(df, args.rapido)

    log(f"fim. tempo total {(time.time() - inicio) / 60:.1f} min")


if __name__ == "__main__":
    main()
