"""
Detector de phishing em e-mails com IA.

Classifica um e-mail como phishing ou legítimo a partir do texto e aponta
os sinais de alerta encontrados — para que a decisão do modelo possa ser
conferida por uma pessoa, não aceita às cegas.

Como funciona
------------
Um classificador treinado com TF-IDF + Regressão Logística (scikit-learn)
sobre uma base de 110 e-mails de exemplo em português (55 phishing e
55 legítimos). Por cima do modelo, uma camada de regras explícitas procura
sinais clássicos de golpe: urgência, link encurtado ou suspeito, pedido de
senha ou dados, prêmio e saudação genérica. Os sinais não mudam a decisão
do modelo — eles explicam por que o e-mail é suspeito.

Uso (linha de comando)
-----------------------
    python detector.py "Sua conta será bloqueada em 24 horas. Clique aqui..."

    python detector.py --avaliar   # acurácia em validação cruzada (5 folds)
                                   # e relatório numa divisão treino/teste
"""

import re
import sys
from pathlib import Path

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline

BASE_DIR = Path(__file__).resolve().parent
DADOS = BASE_DIR / "dados" / "emails_exemplo.csv"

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
    return pd.read_csv(caminho)


def pipeline():
    """TF-IDF de palavras (1-2 grams) + caracteres (3-5 grams) + Regressão Logística."""
    return Pipeline([
        ("features", FeatureUnion([
            ("palavras", TfidfVectorizer(ngram_range=(1, 2), sublinear_tf=True)),
            ("caracteres", TfidfVectorizer(
                analyzer="char_wb", ngram_range=(3, 5), sublinear_tf=True)),
        ])),
        ("clf", LogisticRegression(max_iter=1000)),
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
    """Acurácia média em validação cruzada (5 folds) + relatório numa
    divisão treino/teste (80/20, estratificada)."""
    acuracia_cv = cross_val_score(pipeline(), df["texto"], df["rotulo"], cv=5).mean()

    treino, teste = train_test_split(
        df, test_size=0.2, random_state=42, stratify=df["rotulo"]
    )
    modelo = pipeline().fit(treino["texto"], treino["rotulo"])
    pred = modelo.predict(teste["texto"])
    relatorio = classification_report(
        teste["rotulo"], pred, output_dict=True, zero_division=0
    )

    return {
        "acuracia_cv": round(float(acuracia_cv), 2),
        "relatorio": relatorio,
        "amostras": len(df),
        "n_teste": len(teste),
    }


def main():
    if len(sys.argv) < 2:
        print('Uso: python detector.py "texto do e-mail"')
        print("     python detector.py --avaliar")
        sys.exit(1)

    df = carregar_dados()

    if sys.argv[1] == "--avaliar":
        resultado = avaliar(df)
        print(f"Acurácia média 5-fold: {resultado['acuracia_cv']}")
        print(f"Amostras na base: {resultado['amostras']} (teste: {resultado['n_teste']})")
        print()
        # Relatório legível: re-treina na divisão e imprime o texto.
        treino, teste = train_test_split(
            df, test_size=0.2, random_state=42, stratify=df["rotulo"]
        )
        modelo = pipeline().fit(treino["texto"], treino["rotulo"])
        print(classification_report(teste["rotulo"], modelo.predict(teste["texto"]), zero_division=0))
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
