# Replicação de *Predicting Brazilian Court Decisions* com teste de vazamento de rótulo

Trabalho final da disciplina Tópicos em Aprendizagem de Máquina (UTFPR, Ponta Grossa, 2026/2).
Geraldo Baranoski Junior e Eduardo Henrique Carneiro de Godoi.

Replicamos os experimentos de previsão de resultado do artigo âncora, Lage-Freitas et al. (2022),
*Predicting Brazilian Court Decisions* (PeerJ Computer Science, DOI 10.7717/peerj-cs.904), sobre a
mesma base pública de 4.043 ementas do TJ-AL que os autores disponibilizaram, e acrescentamos três
coisas que o artigo não faz:

1. linha de base da classe majoritária;
2. teste de vazamento de rótulo, mascarando expressões que antecipam o resultado
   (como "sentença mantida" e "recurso não provido") e medindo quanto o F1 cai;
3. curva de aprendizado (quanto dado é preciso) e validação temporal (treina no passado, testa no futuro).

Tudo roda em CPU. Em um notebook com 4 núcleos e 19 GB de RAM o script completo leva cerca de uma hora.

## Pastas

| Pasta | O que tem |
|---|---|
| `codigo/` | `experimentos.py` (roda tudo) e `gerar_figuras.py` (figuras e tabelas de resumo) |
| `dados/brutos/` | CSV original dos autores (separador `<=>`), 9.644 linhas, baixado do repositório deles |
| `dados/processados/` | base filtrada com os 4.043 registros do artigo e a versão mascarada do texto |
| `resultados/` | CSVs com os resultados, `tabelas_resumo.md` com tudo em formato de tabela e `figuras/` |

## Como rodar

```bash
pip install -r codigo/requirements.txt
python3 codigo/experimentos.py            # experimentos completos (~1 h em CPU)
python3 codigo/experimentos.py --rapido   # teste rápido (~2 min, poucos modelos e 2 folds)
python3 codigo/gerar_figuras.py           # figuras em resultados/figuras e resultados/tabelas_resumo.md
```

O script salva o resultado de cada modelo assim que termina e, se for interrompido, retoma de onde parou
(ele lê `resultados/resultados_cenarios.csv` e pula o que já está lá). Para rodar do zero, apague os
arquivos de `resultados/` antes.

## O que o script faz

1. **Carrega e filtra a base** repetindo o código dos autores (remove descrições e rótulos vazios,
   duplicatas por número de processo e por texto, e os rótulos `prejudicada`, `not-cognized` e
   `conflito-competencia`). Resultado: 4.043 registros, com 2.415 "não provido", 866 "parcialmente provido"
   e 762 "provido", igual à Tabela 3 do artigo.
2. **Pré-processa** como os autores: minúsculas, remoção de pontos e acentos, remoção de stopwords em
   português (NLTK) e stemmer Porter (o mesmo do código original, que é um stemmer para inglês).
   Representação por TF-IDF de unigramas, ajustado só no treino de cada fold.
3. **Cenários** do artigo: 1 (base inteira, 3 classes), 2 (balanceado, "não provido" reduzido a 866) e
   3 (binário, "parcial" junto com "provido").
4. **Modelos**: classe majoritária, Gaussian Naive Bayes, árvore de decisão, SVM (RBF), Random Forest com
   profundidade máxima 5 (como na grade do artigo), Random Forest sem limite, XGBoost, regressão logística
   e MLP com uma camada oculta de 128 neurônios. Busca em grade com 3 folds (grades reduzidas das do artigo)
   e avaliação com validação cruzada estratificada de 5 folds. Métricas: F1 macro, precisão e revocação
   macro e acurácia (média e desvio padrão).
5. **Mascaramento**: uma lista de expressões regulares (em `EXPRESSOES_RESULTADO` no script) remove do texto
   os trechos que só existem depois do julgamento. Os cenários 1 e 3 são reavaliados com o texto mascarado,
   usando os mesmos hiperparâmetros do texto original.
6. **Extras**: termos de maior peso na regressão logística (com e sem máscara), curva de aprendizado no
   cenário 1 (frações de 5% a 100% do treino), validação temporal (treino nos 80% mais antigos, teste nos
   20% mais recentes, com a busca em grade refeita só dentro dos 80% de treino) e comparação do stemmer
   Porter com o RSLP e com nenhum stemmer.

## Arquivos de saída

| Arquivo | Conteúdo |
|---|---|
| `resultados/resultados_cenarios.csv` | uma linha por cenário, versão (original ou mascarado) e modelo, com as métricas e os hiperparâmetros escolhidos |
| `resultados/matrizes_confusao.json` | matrizes de confusão somadas nos 5 folds (cenários 1 e 3) |
| `resultados/expressoes_resultado.csv` | frequência de cada expressão de resultado e a distribuição de rótulos nos textos em que ela aparece |
| `resultados/termos_mais_importantes.csv` | 15 termos de maior peso por classe na regressão logística, com e sem máscara |
| `resultados/curva_aprendizado.csv` | F1 macro por fração do treino para regressão logística, SVM e Random Forest |
| `resultados/validacao_temporal.csv` | F1 e acurácia na divisão por data, cenários 1 e 3, com e sem máscara, e os hiperparâmetros escolhidos no treino |
| `resultados/preprocessamento.csv` | Porter, RSLP e sem stemmer, com tamanho do vocabulário e F1 |
| `resultados/estatisticas_base.json` | tamanho da base, distribuição das classes, palavras por texto, datas e versões das bibliotecas |
| `resultados/tabelas_resumo.md` | tudo acima em tabelas, já comparado com os valores do artigo |
| `resultados/figuras/` | F1 com e sem máscara por modelo, curva de aprendizado e matrizes de confusão do XGBoost (PNG e PDF) |

## Resultados principais

| | Cenário 1 (3 classes) | Cenário 3 (binário) |
|---|---|---|
| Melhor modelo (nosso) | XGBoost, F1 0,725 (artigo: 0,702) | XGBoost, F1 0,825 (artigo: 0,802) |
| Mesmo modelo com texto mascarado | F1 0,670 | F1 0,775 |
| Classe majoritária | F1 0,249, acurácia 0,597 | F1 0,374, acurácia 0,597 |
| Textos com expressão de resultado | 1.629 de 4.043 (40,3%) | |

Os cinco modelos clássicos do artigo ficaram a no máximo 2,5 pontos de F1 do valor relatado. O
mascaramento derrubou o F1 de 3 a 6 pontos em todos os modelos acima da linha de base.

## Fontes

- Artigo âncora: https://doi.org/10.7717/peerj-cs.904
- Base e código dos autores: https://github.com/proflage/predicting-brazilian-court-decisions
- Artigo complementar (BrCAD-5): https://doi.org/10.1371/journal.pone.0272287
