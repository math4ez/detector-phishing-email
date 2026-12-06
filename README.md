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

![Demo — exemplo de phishing analisado](docs/screenshots/demo-phishing.png)

![Demo — exemplo legítimo analisado](docs/screenshots/demo-legitimo.png)

A demo acima é a versão estática (HTML + JS) do detector, hospedada no
GitHub Pages do portfólio. Ela replica a camada de sinais de alerta do
projeto em Python. A interface completa, com o modelo treinado, é a do
Streamlit (veja abaixo).

![Interface Streamlit](docs/screenshots/streamlit.png)

## O que ele faz

Dado um e-mail como:

> "Sua conta no banco será bloqueada em 24 horas. Clique aqui imediatamente
> para confirmar sua identidade: http://bit.ly/verificar-conta"

A saída é:

- **Resultado:** PHISHING (probabilidade de phishing 74%)
- **Sinais de alerta:** urgência/pressão, link suspeito ou encurtado, saudação genérica
- **Recomendação:** não clicar em links nem informar dados; acessar o site oficial digitando o endereço no navegador

E para um e-mail legítimo:

> "Bom dia, segue em anexo a ata da reunião de ontem e a planilha com os
> prazos combinados. Qualquer dúvida me chama no Teams."

A saída é **LEGÍTIMO**, sem sinais de alerta.

## Como funciona

Um classificador treinado com **TF-IDF + Regressão Logística**
(scikit-learn) sobre uma base de 110 e-mails de exemplo em português
(55 phishing e 55 legítimos, em 12 categorias — conta bloqueada, prêmio,
boleto falso, atualização cadastral, senha expirada, entrega falsa, e do
lado legítimo: comunicado do trabalho, fatura, newsletter, RH, treinamento
e reunião).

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

`dados/emails_exemplo.csv` — 110 e-mails sintéticos em português,
criados para demonstração:

- **55 phishing** em 6 categorias: conta bloqueada, prêmio/sorteio, boleto falso, atualização cadastral, senha expirada, entrega falsa
- **55 legítimos** em 6 categorias: comunicado do trabalho, fatura, newsletter, RH, treinamento, reunião

Nenhum e-mail real foi usado: não há dados pessoais nem conteúdo de
terceiros na base.

## Resultados

| Métrica | Valor |
| --- | --- |
| Acurácia (validação cruzada, 5 folds) | 1,00 |
| Acurácia (divisão treino/teste 80/20) | 1,00 |
| Precision / recall (phishing e legítimo) | 1,00 / 1,00 |
| Amostras | 110 (55 phishing / 55 legítimos) |

> **Leitura honesta do 1,00:** a base é sintética e segue padrões bem
> marcados, por isso o modelo acerta tudo nela. Em e-mails novos, escritos
> com outras palavras, a confiança cai para algo como 63–74% — o que é
> realista e mostra que o modelo generaliza, mas não é infalível. Com
> e-mails reais, a acurácia seria menor e a base precisaria ser maior.
> Este projeto **não promete 100% no mundo real**.

Reproduza a avaliação com:

```bash
python detector.py --avaliar
```

## Como rodar localmente

```bash
git clone https://github.com/math4ez/detector-phishing-email.git
cd detector-phishing-email
pip install -r requirements.txt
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

## Estrutura

```
├── detector.py                    # treino, avaliação, previsão e sinais de alerta
├── app.py                         # interface web com Streamlit
├── dados/emails_exemplo.csv       # base sintética de 110 e-mails (PT-BR)
├── docs/
│   ├── index.html                 # demo estática (HTML + JS, sem servidor)
│   └── screenshots/               # prints da demo e do Streamlit
├── requirements.txt
├── LICENSE
└── README.md
```

## Decisões de arquitetura

### 1. Como foi moldado o banco de dados?

Não há banco de dados relacional. A base de treino é o arquivo
`dados/emails_exemplo.csv`, com as colunas `texto`, `rotulo` e `categoria`.
São 110 e-mails sintéticos em português, divididos igualmente entre
`phishing` e `legitimo`, com categorias como conta bloqueada, boleto falso,
prêmio/sorteio, comunicado de trabalho e reunião. O modelo é treinado em
memória a partir desse CSV; análises, usuários e resultados não são
persistidos. Essa escolha mantém o projeto simples e reproduzível, mas uma
versão operacional precisaria de uma base versionada e de registros auditáveis
das decisões.

### 2. Como foi resolvida a parte de autenticação?

Não há autenticação, porque a CLI, a interface Streamlit e a demo estática
foram feitas para execução local ou demonstração pública, sem contas e sem
armazenamento dos e-mails analisados. Isso não é suficiente para uso
corporativo: se o detector fosse exposto como serviço, seriam necessários
SSO/OAuth2, controle de acesso, limites de uso, registro de auditoria e uma
política de retenção para o conteúdo dos e-mails.

### 3. Como foram integrados os serviços externos, se houver?

Não há integração com serviços externos. O texto não é enviado para uma API,
não há consulta a listas de domínios maliciosos e os links encontrados não são
acessados. Bibliotecas como scikit-learn, pandas e Streamlit são dependências
locais. Os únicos links externos são de navegação para o portfólio e para o
repositório.

### 4. Como foram tratados os erros?

A interface impede a análise de texto vazio e a CLI mostra as instruções de
uso quando nenhum e-mail é informado. Quando o modelo classifica uma mensagem
como legítima, mas encontra sinais de alerta, a recomendação pede conferência
manual do remetente e do link. Erros de leitura do CSV ou de treino ainda não
recebem uma mensagem amigável própria e aparecem como erro da aplicação.
Também não existe uma fila de revisão para casos de baixa confiança; esse é um
limite conhecido para uma eventual versão de produção.

### 5. Como foi estruturado o projeto e por quê?

`detector.py` concentra carregamento dos dados, treino, avaliação, previsão e
regras de sinais de alerta. `app.py` é apenas a interface Streamlit e
`docs/index.html` é a demo estática. Essa separação permite usar o núcleo pela
linha de comando, testar a lógica sem a interface e publicar uma demonstração
sem servidor. A demo replica a camada de sinais e estima o risco por regras;
ela não executa o modelo treinado em Python.

### 6. Como foi utilizada a IA dentro desse software?

A IA é um classificador supervisionado clássico. O texto é vetorizado com
TF-IDF de palavras (1–2 gramas) e de caracteres (3–5 gramas), combinado em um
`FeatureUnion`, e classificado por regressão logística. O sistema devolve o
rótulo, a probabilidade de phishing e a confiança. Por cima do modelo, regras
explícitas procuram urgência, links suspeitos, pedido de dados, prêmio,
cobrança com ameaça e saudação genérica para explicar a decisão. Não há LLM
nem chamada a um serviço de IA externo.

## Limitações (honestidade técnica)

- A base de treino é **sintética e pequena** (110 exemplos), criada para
  demonstração. Golpes reais variam muito mais — com e-mails reais, a
  acurácia cai e a base precisa crescer.
- O modelo é clássico (TF-IDF + regressão logística), não um LLM: é rápido,
  roda localmente e não precisa de chave de API.
- Os sinais de alerta são regras fixas: úteis para explicar a decisão, mas
  um golpista pode evitá-los escrevendo de forma mais "normal".
- Este detector é uma **ferramenta de apoio**: na dúvida, não clique e
  confirme pelo canal oficial.

## Próximos passos

- [ ] Treinar com uma base pública real de phishing (ex.: PhishTank, Enron)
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
