# Detector de phishing em e-mails com IA

[![Python](https://img.shields.io/badge/Python-3.10%2B-blue)](https://www.python.org/)
[![scikit-learn](https://img.shields.io/badge/scikit--learn-1.9-orange)](https://scikit-learn.org/)
[![Streamlit](https://img.shields.io/badge/Streamlit-app-red)](https://streamlit.io/)
[![License: MIT](https://img.shields.io/badge/License-MIT-green)](LICENSE)

> **Experimente agora, sem instalar nada:** [**Demo ao vivo**](https://math4ez.github.io/Portfolio-PRINCIPAL/detector-phishing/) — cole um e-mail e veja a análise na hora.

Classificação automática de e-mails: a partir do texto, a IA identifica se
o e-mail é **phishing ou legítimo** e aponta os **sinais de alerta**
encontrados — para que a decisão possa ser conferida por uma pessoa, não
aceita às cegas.

O projeto nasceu da rotina real de um analista de suporte N2: usuários
recebem e-mails de golpe todos os dias ("sua conta será bloqueada", "você
ganhou um prêmio") e nem sempre sabem distinguir do e-mail legítimo.

## Demonstração

A [demo ao vivo](https://math4ez.github.io/Portfolio-PRINCIPAL/detector-phishing/)
é a versão estática (HTML + JS) do detector, hospedada no GitHub Pages
do portfólio. Ela replica a camada de sinais de alerta do projeto em
Python. A interface completa, com o modelo treinado, é a do Streamlit
(veja abaixo).

## O que ele faz

Dado um e-mail como:

> "Sua conta no banco será bloqueada em 24 horas. Clique aqui imediatamente
> para confirmar sua identidade: http://bit.ly/verificar-conta"

A saída é:

- **Resultado:** PHISHING (probabilidade de phishing 77%)
- **Sinais de alerta:** urgência/pressão, link suspeito ou encurtado, saudação genérica
- **Recomendação:** não clicar em links nem informar dados; acessar o site oficial digitando o endereço no navegador

E para um e-mail legítimo:

> "Bom dia, segue em anexo a ata da reunião de ontem e a planilha com os
> prazos combinados. Qualquer dúvida me chama no Teams."

A saída é **LEGÍTIMO**, sem sinais de alerta.

## Como funciona

Um classificador treinado com **TF-IDF + Regressão Logística**
(scikit-learn) sobre **3.043 e-mails reais públicos** — 1.545 phishing
e 1.498 legítimos, majoritariamente em inglês (dataset `Nazario_5`,
ver seção Dataset).

Por cima do modelo, uma camada de **regras explícitas** procura sinais
clássicos de golpe. Os sinais não mudam a decisão do modelo: eles
**explicam** por que o e-mail é suspeito, o que em segurança é tão
importante quanto o "sim/não".

### Sinais de alerta detectados

| Sinal | O que procura |
| --- | --- |
| Urgência / pressão | "urgente", "agora mesmo", "24 horas", "será bloqueada", "última chance" |
| Link suspeito ou encurtado | bit.ly, tinyurl, `http://`, "clique aqui" |
| Pedido de senha ou dados | senha, CPF, dados bancários, "confirme seus dados" |
| Prêmio ou oferta boa demais | "você ganhou", prêmio, sorteio, vale-compras |
| Cobrança com ameaça | protesto, negativação, "nome será incluído" |
| Saudação genérica | "Prezado cliente", "caro cliente" |

## Dataset

**Fonte:** arquivo `Nazario_5.csv` de *Phishing Email Curated Datasets*
(Champa, Rabbi & Zibran), publicado no Zenodo sob **CC BY 4.0** —
DOI [10.5281/zenodo.8339691](https://doi.org/10.5281/zenodo.8339691).
O arquivo reúne 1.565 e-mails reais de phishing do corpus Nazario
(Jose Nazario, também CC BY 4.0) e 1.500 e-mails legítimos de corpora
públicos curados pelos autores.

**Preparação** (`dados/preparar_dados.py`, reproduzível): baixa o CSV
da fonte oficial no Zenodo, verifica o MD5 publicado, usa só
**assunto + corpo** (remetente, destinatário e data são descartados),
anonimiza URLs, endereços de e-mail, números longos e os nomes das
organizações de origem, remove textos com menos de 20 caracteres,
artefatos de pasta de correio e duplicatas exatas. Resultado:
**3.043 e-mails (1.545 phishing / 1.498 legítimos)**.

Os e-mails reais **não são versionados neste repositório** (o CSV
preparado fica local, ignorado pelo Git): mesmo com licença permissiva,
corpos de e-mail antigos podem conter nomes e dados de terceiros.
Quem quiser reproduzir roda o script de preparação.

## Resultados

Divisão treino/teste 80/20 estratificada, seed fixa (`random_state=42`),
duplicatas exatas removidas **antes** da divisão. Treino: 2.434
e-mails (1.236 phishing / 1.198 legítimos). Teste: 609 e-mails
(309 phishing / 300 legítimos).

| Métrica (teste) | Valor |
| --- | --- |
| Acurácia | 0,9918 |
| Precisão (phishing) | 0,9903 |
| Recall (phishing) | 0,9935 |
| F1 (phishing) | 0,9919 |
| Precisão (legítimo) | 0,9933 |
| Recall (legítimo) | 0,9900 |
| F1 (legítimo) | 0,9917 |

Matriz de confusão (linhas = classe real, colunas = classe prevista):

|  | Previsto legítimo | Previsto phishing |
| --- | --- | --- |
| **Real legítimo** | 297 | 3 |
| **Real phishing** | 2 | 307 |

> **Leitura honesta do 0,9918:** é alto demais para ser lido como
> desempenho no mundo real. As duas classes vêm de corpora diferentes
> e de épocas diferentes (phishing coletado numa caixa pessoal;
> legítimos de corpora corporativos/acadêmicos antigos), então parte
> do que o modelo aprende é o *estilo da fonte*, não só o golpe —
> mesmo removendo cabeçalhos e identificadores. Além disso, os
> e-mails de treino são majoritariamente em inglês e antigos: em
> português, exemplos simples de phishing são classificados
> corretamente, mas um e-mail legítimo curto em português ficou com
> 44% de probabilidade de phishing. Este projeto **não promete
> 99% em e-mails novos**; a métrica vale para este dataset, nesta
> divisão. Registro em `dados/metricas.json`.

Reproduza a avaliação com:

```bash
python dados/preparar_dados.py   # baixa e prepara o dataset
python detector.py --avaliar
```

## Como rodar localmente

```bash
git clone https://github.com/math4ez/detector-phishing-email.git
cd detector-phishing-email
pip install -r requirements.txt
python dados/preparar_dados.py   # baixa o dataset público e prepara o CSV local
```

**Linha de comando:**

```bash
python detector.py "Parabéns! Você ganhou R$ 5.000. Clique no link para resgatar..."
python detector.py --avaliar   # acurácia e relatório de classificação
```

**Interface web (Streamlit):**

```bash
streamlit run app.py
```

Na interface, dá para colar qualquer e-mail ou testar os 3 exemplos
prontos: um phishing, um legítimo e um duvidoso (fatura com link para pagar).

**Demo estática (sem servidor):**

```bash
# abra docs/index.html no navegador — é a mesma demo que está no ar
```

## Testes

```bash
python -m unittest discover -s tests -v
```

Os testes unitários validam os 6 grupos de sinais de alerta, o pipeline TF-IDF + Regressão Logística em um conjunto sintético (sem depender do download prévio do Zenodo), a estrutura de saída de `prever()` / `avaliar()` e o erro amigável quando o CSV ainda não foi gerado.

## Estrutura

```
├── detector.py                    # treino, avaliação, previsão e sinais de alerta
├── app.py                         # interface web com Streamlit
├── dados/
│   ├── preparar_dados.py          # baixa (Zenodo) e prepara o dataset real
│   ├── metricas.json              # métricas registradas da avaliação
│   └── emails_reais.csv           # gerado localmente, fora do Git
├── docs/
│   └── index.html                 # demo estática (HTML + JS, sem servidor)
├── tests/
│   └── test_detector.py           # testes unitários de sinais, pipeline e erros
├── requirements.txt
├── LICENSE
└── README.md
```

## Decisões de arquitetura

### 1. Como foi moldado o banco de dados?

Não há banco de dados relacional. A base de treino é um CSV local
(`dados/emails_reais.csv`, gerado por `dados/preparar_dados.py` e fora
do Git), com as colunas `texto`, `rotulo` (`phishing`/`legitimo`) e
`fonte`. São 3.043 e-mails reais públicos do dataset `Nazario_5`
(Zenodo, CC BY 4.0), só com assunto + corpo anonimizado — sem
remetente, destinatário ou data. O modelo é treinado em memória a
partir desse CSV; análises, usuários e resultados não são persistidos.
Uma versão operacional precisaria de uma base versionada e de
registros auditáveis das decisões.

### 2. Como foi resolvida a parte de autenticação?

Não há autenticação, porque a CLI, a interface Streamlit e a demo estática
foram feitas para execução local ou demonstração pública, sem contas e sem
armazenamento dos e-mails analisados. Isso não é suficiente para uso
corporativo: se o detector fosse exposto como serviço, seriam necessários
SSO/OAuth2, controle de acesso, limites de uso, registro de auditoria e uma
política de retenção para o conteúdo dos e-mails.

### 3. Como foram integrados os serviços externos, se houver?

A única integração externa é o download do dataset: o script
`dados/preparar_dados.py` baixa o `Nazario_5.csv` da API pública do
Zenodo e confere o MD5 publicado antes de usar. Na análise em si não
há serviço externo: o texto não é enviado para uma API, não há
consulta a listas de domínios maliciosos e os links encontrados não
são acessados. Bibliotecas como scikit-learn, pandas e Streamlit são
dependências locais.

### 4. Como foram tratados os erros?

A interface impede a análise de texto vazio e a CLI mostra as instruções de
uso quando nenhum e-mail é informado. Se o dataset ainda não foi
preparado, CLI e Streamlit mostram a instrução de rodar
`python dados/preparar_dados.py` em vez de um traceback. No download,
um MD5 divergente descarta o arquivo e interrompe a preparação.
Quando o modelo classifica uma mensagem como legítima, mas encontra
sinais de alerta, a recomendação pede conferência manual do remetente
e do link. Não existe uma fila de revisão para casos de baixa
confiança; esse é um limite conhecido para uma eventual versão de
produção.

### 5. Como foi estruturado o projeto e por quê?

`detector.py` concentra carregamento dos dados, treino, avaliação, previsão e
regras de sinais de alerta. `dados/preparar_dados.py` isola o download
e a anonimização do dataset, para o núcleo não depender da rede.
`app.py` é apenas a interface Streamlit e
`docs/index.html` é a demo estática. Essa separação permite usar o núcleo pela
linha de comando, testar a lógica sem a interface e publicar uma demonstração
sem servidor. A demo replica a camada de sinais e estima o risco por regras;
ela não executa o modelo treinado em Python.

### 6. Como foi utilizada a IA dentro desse software?

A IA é um classificador supervisionado clássico, treinado em 3.043
e-mails reais públicos (majoritariamente em inglês). O texto é vetorizado com
TF-IDF de palavras (1–2 gramas) e de caracteres (3–5 gramas), combinado em um
`FeatureUnion`, e classificado por regressão logística com
`class_weight="balanced"`. O sistema devolve o
rótulo, a probabilidade de phishing e a confiança. Por cima do modelo, regras
explícitas procuram urgência, links suspeitos, pedido de dados, prêmio,
cobrança com ameaça e saudação genérica para explicar a decisão. Não há LLM
nem chamada a um serviço de IA externo.

## Limitações (honestidade técnica)

- As classes vêm de **corpora e épocas diferentes** (phishing de uma
  caixa pessoal; legítimos de corpora antigos), então a acurácia de
  0,9918 no teste superestima o desempenho em e-mails novos — parte do
  sinal é o estilo da fonte, mesmo sem cabeçalhos.
- Os e-mails de treino são **majoritariamente em inglês e antigos**;
  golpes atuais em português podem escapar, e e-mails legítimos
  curtos em português já ficaram perto da fronteira (44% de
  probabilidade de phishing num exemplo simples). As regras de sinais
  em português ajudam a explicar, mas não corrigem o modelo.
- Quase-duplicatas (mesma campanha com pequenas variações) podem
  existir entre treino e teste; só duplicatas exatas foram removidas.
- O modelo é clássico (TF-IDF + regressão logística), não um LLM: é rápido,
  roda localmente e não precisa de chave de API.
- Os sinais de alerta são regras fixas: úteis para explicar a decisão, mas
  um golpista pode evitá-los escrevendo de forma mais "normal".
- Este detector é uma **ferramenta de apoio**: na dúvida, não clique e
  confirme pelo canal oficial.

## Próximos passos

- [ ] Validar num segundo dataset independente e mais recente, idealmente em português
- [ ] Analisar também o remetente e os cabeçalhos do e-mail, não só o texto
- [ ] Expor como API (FastAPI) para integrar ao antispam ou ao sistema de chamados
- [ ] Adicionar detecção de URLs maliciosas com verificação de domínio

## Tecnologias

Python · scikit-learn · pandas · Streamlit · HTML + JavaScript (demo)

## Autor

**Matheus Brasil** — Analista de Suporte N2 · Governança de TI · Foco em IA

- Portfólio: [math4ez.github.io/Portfolio-PRINCIPAL](https://math4ez.github.io/Portfolio-PRINCIPAL/)
- LinkedIn: [linkedin.com/in/matheus-brasil-8a0528203](https://www.linkedin.com/in/matheus-brasil-8a0528203)
- GitHub: [github.com/math4ez](https://github.com/math4ez)

## Licença

© 2026 Matheus Brasil. Todos os direitos reservados. Este código é disponibilizado apenas para visualização no portfólio; não é permitido copiar, usar, modificar ou redistribuir sem autorização prévia.
