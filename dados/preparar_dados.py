"""
Baixa e prepara o dataset público real usado pelo detector.

Fonte: "Phishing Email Curated Datasets" (Champa, Rabbi & Zibran),
arquivo Nazario_5.csv, publicado no Zenodo sob CC BY 4.0.
DOI: 10.5281/zenodo.8339691
https://zenodo.org/records/8339691

O arquivo reúne 1.565 e-mails reais de phishing do corpus Nazario
(Jose Nazario, CC BY 4.0) e 1.500 e-mails legítimos de corpora
públicos curados pelos autores. Os textos são majoritariamente em
inglês e de anos anteriores (ver limitações no README).

Este script NÃO redistribui os e-mails: ele baixa da fonte oficial,
verifica o MD5 publicado no Zenodo, descarta cabeçalhos
(remetente/destinatário/data), anonimiza URLs, endereços de e-mail,
números longos e nomes das organizações de origem, remove duplicatas
exatas e grava o resultado localmente em dados/emails_reais.csv
(ignorado pelo Git). Nenhum e-mail real é versionado neste repo.

Uso:
    python dados/preparar_dados.py
"""

import hashlib
import re
import sys
import urllib.request
from pathlib import Path

import pandas as pd

URL = "https://zenodo.org/api/records/8339691/files/Nazario_5.csv/content"
MD5_ESPERADO = "45db8330ea4aabbf72f5199949ae03e5"  # publicado no Zenodo
BASE_DIR = Path(__file__).resolve().parent
BRUTO = BASE_DIR / "brutos" / "Nazario_5.csv"
SAIDA = BASE_DIR / "emails_reais.csv"


def baixar() -> Path:
    BRUTO.parent.mkdir(parents=True, exist_ok=True)
    if BRUTO.exists() and hashlib.md5(BRUTO.read_bytes()).hexdigest() == MD5_ESPERADO:
        print(f"Arquivo já baixado e íntegro: {BRUTO}")
        return BRUTO
    print(f"Baixando {URL} ...")
    req = urllib.request.Request(URL, headers={"User-Agent": "detector-phishing-email/1.0"})
    with urllib.request.urlopen(req, timeout=120) as resp, open(BRUTO, "wb") as f:
        while True:
            bloco = resp.read(1024 * 256)
            if not bloco:
                break
            f.write(bloco)
    md5 = hashlib.md5(BRUTO.read_bytes()).hexdigest()
    if md5 != MD5_ESPERADO:
        BRUTO.unlink(missing_ok=True)
        raise SystemExit(
            f"MD5 não confere (esperado {MD5_ESPERADO}, obtido {md5}). "
            "Arquivo descartado; tente novamente."
        )
    print(f"Download ok, MD5 confere: {md5}")
    return BRUTO


def anonimizar(texto: str) -> str:
    """Remove identificadores do texto: URLs, e-mails, números longos
    e os nomes das organizações de origem dos corpora (evita que o
    modelo aprenda a fonte em vez do conteúdo)."""
    texto = re.sub(r"https?://\S+|www\.\S+", " URL ", texto, flags=re.I)
    texto = re.sub(r"[\w.+-]+@[\w-]+\.[\w.-]+", " EMAIL ", texto)
    texto = re.sub(r"\b\d{7,}\b", " NUMERO ", texto)
    texto = re.sub(r"\b(enron|monkey)\b", " ORG ", texto, flags=re.I)
    return re.sub(r"\s+", " ", texto).strip()


def preparar(caminho_bruto: Path) -> pd.DataFrame:
    bruto = pd.read_csv(caminho_bruto, low_memory=False)
    print(f"Linhas brutas: {len(bruto)} | rótulos: {bruto['label'].value_counts().to_dict()}")

    # Só assunto + corpo: remetente, destinatário e data são descartados
    # (são identificadores e vazariam a fonte de cada classe).
    texto = (bruto["subject"].fillna("") + "\n" + bruto["body"].fillna("")).map(anonimizar)
    df = pd.DataFrame({
        "texto": texto,
        "rotulo": bruto["label"].map({1: "phishing", 0: "legitimo"}),
        "fonte": "nazario_5_zenodo_ccby4",
    })
    df = df.dropna(subset=["rotulo"])
    df = df[df["texto"].str.len() >= 20]
    df = df[~df["texto"].str.contains("DON'T DELETE THIS MESSAGE", case=False)]
    df = df.drop_duplicates(subset=["texto"]).reset_index(drop=True)
    return df


def main():
    df = preparar(baixar())
    df.to_csv(SAIDA, index=False)
    contagem = df["rotulo"].value_counts().to_dict()
    print(f"Gravado {SAIDA}: {len(df)} e-mails {contagem}")
    print("Agora rode: python detector.py --avaliar")


if __name__ == "__main__":
    sys.exit(main())
