"""
Detector de phishing em e-mails com IA.

Classifica um e-mail como phishing ou legítimo a partir do texto e aponta
os sinais de alerta encontrados — para que a decisão do modelo possa ser
conferida por uma pessoa, não aceita às cegas.

Como funciona
------------
Um classificador treinado com TF-IDF + Regressão Logística (scikit-learn)
sobre 3.043 e-mails reais públicos (1.545 phishing e 1.498 legítimos,
majoritariamente em inglês; ver dados/preparar_dados.py e o README).
Por cima do modelo, uma camada de regras explícitas em português procura
sinais clássicos de golpe: urgência, link encurtado ou suspeito, pedido de
senha ou dados, prêmio e saudação genérica. Os sinais não mudam a decisão
do modelo — eles explicam por que o e-mail é suspeito.

Uso (linha de comando)
-----------------------
    python detector.py "Sua conta será bloqueada em 24 horas. Clique aqui..."

    python dados/preparar_dados.py  # baixa e prepara o dataset público
    python detector.py --avaliar   # métricas numa divisão treino/teste 80/20
"""

import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent
DADOS = BASE_DIR / "dados" / "emails_reais.csv"

# Sinais de alerta: (nome do sinal, explicação, padrões a procurar).
# Regras explícitas e auditáveis — na segurança, é importante saber *por que*
# um e-mail foi sinalizado, e não só receber um "sim/não" do modelo.
SINAIS = [
    (
        "Urgência / pressão",
        "O e-mail pressiona para agir rápido, com prazo curto ou ameaça de bloqueio.",
        ["urgente", "urgência", "imediatamente", "agora mesmo", "24 horas", "12 horas",
         "ainda hoje", "será bloqueada", "será suspensa", "será cancelad",
         "perderá o acesso", "não perca", "última chance"],
    ),
    (
        "Link suspeito ou encurtado",
        "Há link encurtado (bit.ly e similares) ou um 'clique aqui' levando para fora.",
        [r"bit\.ly", r"tinyurl", r"goo\.gl", r"t\.co/", r"is\.gd", r"cutt\.ly",
         r"http://", r"https?://\S+\.xyz", "clique aqui", "clique no link", "acesse o link"],
    ),
    (
        "Pedido de senha ou dados sensíveis",
        "O e-mail pede senha, CPF, dados bancários ou código de segurança.",
        ["senha", "cpf", "dados bancários", "número do cartão", "código de segurança",
         "confirme seus dados", "informe seus dados", "atualize seu cadastro",
         "informe sua senha", "dados do cartão"],
    ),
    (
        "Prêmio ou oferta boa demais",
        "Promessa de prêmio, sorteio ou dinheiro fácil — isca clássica de golpe.",
        ["você ganhou", "ganhou", "prêmio", "sorteio", "resgatar seu prêmio",
         "sortudo", "selecionado", "vale-compras", "viagem com tudo pago"],
    ),
    (
        "Cobrança com ameaça",
        "Ameaça de protesto, negativação ou juros para forçar o pagamento.",
        ["protesto", "negativação", "nome será incluído", "órgãos de proteção ao crédito",
         "evite juros", "será enviado para protesto"],
    ),
    (
        "Saudação genérica",
        "O e-mail não chama você pelo nome — 'Prezado cliente' é típico de disparo em massa.",
        ["prezado cliente", "prezado(a) cliente", "caro cliente", "prezado usuário"],
    ),
]


def detectar_sinais(texto: str) -> list:
    """Procura sinais de alerta no texto e devolve uma lista de dicionários
    com o nome do sinal e a explicação."""
    t = texto.lower()
    encontrados = []
    for nome, explicacao, padroes in SINAIS:
        for padrao in padroes:
            # Padrões com caracteres de regex são tratados como regex;
            # os demais, como texto simples.
            if any(c in padrao for c in r"\.+*?[]()|"):
                achou = re.search(padrao, t) is not None
            else:
                achou = padrao in t
            if achou:
                encontrados.append({"sinal": nome, "explicacao": explicacao})
                break
    return encontrados


def carregar_dados(caminho=DADOS) -> pd.DataFrame:
    if not Path(caminho).exists():
        raise FileNotFoundError(
            f"Dataset não encontrado em {caminho}. "
            "Rode primeiro: python dados/preparar_dados.py "
            "(baixa o dataset público do Zenodo e prepara o CSV local)."
        )
    return pd.read_csv(caminho)


def pipeline():
    """TF-IDF de palavras (1-2 grams) + caracteres (3-5 grams) + Regressão Logística."""
    return Pipeline([
        ("features", FeatureUnion([
            ("palavras", TfidfVectorizer(
                ngram_range=(1, 2), sublinear_tf=True, min_df=2, max_features=30000)),
            ("caracteres", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True,
                min_df=2, max_features=30000)),
        ])),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
    ])


def treinar(df: pd.DataFrame):
    """Treina o classificador e devolve o modelo."""
    modelo = pipeline()
    modelo.fit(df["texto"], df["rotulo"])
    return modelo


def prever(texto: str, modelo) -> dict:
    """Classifica um e-mail e devolve rótulo, probabilidade de phishing,
    confiança e os sinais de alerta encontrados."""
    rotulo = str(modelo.predict([texto])[0])
    probas = modelo.predict_proba([texto])[0]
    classes = list(modelo.classes_)
    prob_phishing = float(probas[classes.index("phishing")])
    confianca = float(probas.max())
    sinais = detectar_sinais(texto)

    if rotulo == "phishing":
        recomendacao = (
            "Não clique em links nem informe dados. Confira o remetente e, "
            "na dúvida, acesse o site oficial digitando o endereço no navegador."
        )
    elif sinais:
        recomendacao = (
            "O modelo classificou como legítimo, mas há sinais de atenção — "
            "vale conferir o remetente e o link antes de clicar."
        )
    else:
        recomendacao = "Nenhum sinal de alerta encontrado. Mesmo assim, confira o remetente antes de clicar em links."

    return {
        "rotulo": rotulo,
        "probabilidade_phishing": round(prob_phishing, 2),
        "confianca": round(confianca, 2),
        "sinais": sinais,
        "recomendacao": recomendacao,
    }


def avaliar(df: pd.DataFrame) -> dict:
    """Métricas numa divisão treino/teste 80/20 estratificada, com seed
    fixa (42) para reprodutibilidade. As duplicatas exatas já foram
    removidas na preparação, antes da divisão."""
    treino, teste = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["rotulo"]
    )
    modelo = pipeline().fit(treino["texto"], treino["rotulo"])
    pred = modelo.predict(teste["texto"])
    rotulos = ["legitimo", "phishing"]
    return {
        "amostras": len(df),
        "n_treino": len(treino),
        "n_teste": len(teste),
        "treino_por_classe": treino["rotulo"].value_counts().to_dict(),
        "teste_por_classe": teste["rotulo"].value_counts().to_dict(),
        "acuracia": float(accuracy_score(teste["rotulo"], pred)),
        "precisao_phishing": float(precision_score(teste["rotulo"], pred, pos_label="phishing", zero_division=0)),
        "recall_phishing": float(recall_score(teste["rotulo"], pred, pos_label="phishing", zero_division=0)),
        "f1_phishing": float(f1_score(teste["rotulo"], pred, pos_label="phishing", zero_division=0)),
        "precisao_legitimo": float(precision_score(teste["rotulo"], pred, pos_label="legitimo", zero_division=0)),
        "recall_legitimo": float(recall_score(teste["rotulo"], pred, pos_label="legitimo", zero_division=0)),
        "f1_legitimo": float(f1_score(teste["rotulo"], pred, pos_label="legitimo", zero_division=0)),
        # Linhas = classe real, colunas = classe prevista, ordem: legitimo, phishing
        "matriz_confusao": confusion_matrix(teste["rotulo"], pred, labels=rotulos).tolist(),
        "relatorio": classification_report(teste["rotulo"], pred, output_dict=True, zero_division=0),
    }


def main():
    if len(sys.argv) < 2:
        print('Uso: python detector.py "texto do e-mail"')
        print("     python detector.py --avaliar")
        sys.exit(1)

    try:
        df = carregar_dados()
    except FileNotFoundError as erro:
        print(erro)
        sys.exit(1)

    if sys.argv[1] == "--avaliar":
        r = avaliar(df)
        print(f"Amostras: {r['amostras']} (treino: {r['n_treino']} {r['treino_por_classe']} | "
              f"teste: {r['n_teste']} {r['teste_por_classe']})")
        print(f"Acurácia (teste): {r['acuracia']:.4f}")
        print(f"Phishing  — precisão {r['precisao_phishing']:.4f} | recall {r['recall_phishing']:.4f} | F1 {r['f1_phishing']:.4f}")
        print(f"Legítimo  — precisão {r['precisao_legitimo']:.4f} | recall {r['recall_legitimo']:.4f} | F1 {r['f1_legitimo']:.4f}")
        print("Matriz de confusão (linhas=real, colunas=previsto; ordem: legitimo, phishing):")
        for linha in r["matriz_confusao"]:
            print(f"  {linha}")
        return

    texto = " ".join(sys.argv[1:])
    modelo = treinar(df)
    resultado = prever(texto, modelo)

    rotulo = "🚨 PHISHING" if resultado["rotulo"] == "phishing" else "✅ LEGÍTIMO"
    print(f"Resultado: {rotulo}")
    print(f"Probabilidade de phishing: {resultado['probabilidade_phishing']:.0%}")
    print(f"Confiança do modelo: {resultado['confianca']:.0%}")
    if resultado["sinais"]:
        print("Sinais de alerta:")
        for s in resultado["sinais"]:
            print(f"  - {s['sinal']}: {s['explicacao']}")
    else:
        print("Sinais de alerta: nenhum encontrado.")
    print(f"Recomendação: {resultado['recomendacao']}")


if __name__ == "__main__":
    main()
