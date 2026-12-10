"""Interface web do detector de phishing em e-mails (Streamlit).

Execute com:
    streamlit run app.py
"""

import streamlit as st

from detector import carregar_dados, prever, treinar

st.set_page_config(page_title="Detector de Phishing — IA", page_icon="🛡️")

st.title("🛡️ Detector de phishing em e-mails")
st.write(
    "Cole o texto de um e-mail suspeito e a IA classifica como phishing ou "
    "legítimo — e mostra os sinais de alerta encontrados, para você conferir."
)


@st.cache_resource
def carregar_modelo():
    df = carregar_dados()
    return treinar(df)


try:
    modelo = carregar_modelo()
except FileNotFoundError as erro:
    st.error(str(erro))
    st.stop()

EXEMPLOS = {
    "🚨 Phishing — conta bloqueada": (
        "Sua conta no banco será bloqueada em 24 horas. Identificamos uma tentativa "
        "de acesso suspeita na sua conta. Clique aqui imediatamente para confirmar sua "
        "identidade e evitar o bloqueio: http://bit.ly/verificar-conta. Se você não "
        "confirmar em 24 horas, sua conta será suspensa."
    ),
    "✅ Legítimo — comunicado do trabalho": (
        "Olá, equipe. Informamos que a manutenção programada da rede será na "
        "sexta-feira, das 18h às 20h. Em caso de dúvidas, procure o suporte interno "
        "pelo ramal 4020 ou abra um chamado no sistema oficial. Atenciosamente, Equipe de TI."
    ),
    "⚠️ Duvidoso — fatura com link para pagar": (
        "Olá, sua fatura de R$ 349,90 está vencida. Para evitar juros, clique aqui "
        "para pagar agora: http://bit.ly/pagar-fatura. O pagamento deve ser feito "
        "ainda hoje, caso contrário seu nome será incluído nos órgãos de proteção ao crédito."
    ),
}

escolha = st.selectbox(
    "Ou escolha um e-mail de exemplo:",
    [""] + list(EXEMPLOS.keys()),
    format_func=lambda t: "— Escolha —" if not t else t,
)

texto = st.text_area(
    "Texto do e-mail:",
    value=EXEMPLOS.get(escolha, ""),
    height=150,
    placeholder="Ex.: Parabéns! Você ganhou R$ 5.000 no nosso sorteio. Clique no link para resgatar...",
)

if st.button("Analisar e-mail", type="primary"):
    if not texto.strip():
        st.warning("Cole o texto de um e-mail ou escolha um exemplo primeiro.")
    else:
        resultado = prever(texto, modelo)

        if resultado["rotulo"] == "phishing":
            st.error("🚨 **PHISHING** — e-mail suspeito")
        else:
            st.success("✅ **LEGÍTIMO** — sem indício de golpe")

        col1, col2 = st.columns(2)
        col1.metric("Probabilidade de phishing", f"{resultado['probabilidade_phishing']:.0%}")
        col2.metric("Confiança do modelo", f"{resultado['confianca']:.0%}")

        st.subheader("Sinais de alerta encontrados")
        if resultado["sinais"]:
            for s in resultado["sinais"]:
                st.warning(f"**{s['sinal']}** — {s['explicacao']}")
        else:
            st.info("Nenhum sinal de alerta encontrado no texto.")

        st.subheader("O que fazer")
        st.info(resultado["recomendacao"])

with st.expander("Como funciona"):
    st.write(
        "Um classificador treinado com TF-IDF + Regressão Logística (scikit-learn) "
        "sobre 3.043 e-mails reais públicos (1.545 phishing e 1.498 legítimos, "
        "majoritariamente em inglês — dataset Nazario_5, Zenodo, CC BY 4.0). "
        "Acurácia de 0,9918 no teste (609 e-mails), com a ressalva de que as "
        "classes vêm de corpora diferentes e antigos (ver README). "
        "Além do modelo, regras explícitas procuram sinais clássicos de golpe — "
        "urgência, link encurtado, pedido de senha ou dados, prêmio e saudação "
        "genérica — para explicar por que o e-mail é suspeito."
    )

st.caption(
    "Treinado com e-mails reais públicos (majoritariamente em inglês); "
    "os sinais de alerta são regras em português. "
    "Este detector é uma ferramenta de apoio: na dúvida, não clique e confirme "
    "pelo canal oficial."
)
