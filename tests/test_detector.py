import unittest
from pathlib import Path

import pandas as pd

import detector


def _mini_dataset() -> pd.DataFrame:
    """Dataset sintético pequeno apenas para testar o pipeline sem depender do download do Zenodo."""
    phishing_msgs = [
        "Urgente: sua conta será bloqueada em 24 horas. Clique aqui http://bit.ly/verificar e informe sua senha.",
        "Prezado cliente, atualize seu cadastro imediatamente ou perderá o acesso. Informe CPF e dados bancários.",
        "Parabéns! Você ganhou um prêmio de R$ 5.000 no sorteio. Acesse o link http://promo.xyz para resgatar seu prêmio.",
        "Aviso de protesto: seu nome será incluído nos órgãos de proteção ao crédito. Evite juros clicando no link.",
        "Urgência máxima: confirme seus dados e código de segurança do cartão ainda hoje em http://tinyurl.com/banco.",
        "Última chance: conta será suspensa agora mesmo, clique no link e informe sua senha e número do cartão.",
        "Caro cliente, vale-compras sorteado para você! Clique aqui para atualizar seu cadastro e resgatar seu prêmio.",
        "Cobrança com ameaça de negativação imediata. Acesse o link http://fatura.xyz e confirme seus dados.",
        "Sua conta será cancelada em 12 horas! Não perca o acesso, informe sua senha em http://bit.ly/reset.",
        "Prezado usuário, você foi selecionado para viagem com tudo pago. Informe CPF e dados do cartão agora mesmo.",
    ]
    legit_msgs = [
        "Bom dia, segue em anexo a ata da reunião de alinhamento de ontem e o cronograma da sprint.",
        "Olá equipe, a janela de manutenção do servidor de arquivos está agendada para sábado às 08h.",
        "Confirmando o agendamento da reunião técnica amanhã às 10h pelo Teams para revisar o relatório mensal.",
        "Oi Ana, atualizei a planilha de inventário de estações de trabalho na pasta compartilhada do setor.",
        "Obrigado pelo retorno rápido no chamado #4821. O acesso à impressora do terceiro andar já normalizou.",
        "Pessoal, compartilhei o documento com o resumo dos indicadores de SLA do último trimestre para revisão.",
        "Boa tarde, poderia validar se o novo usuário já consegue acessar o grupo de e-mail do departamento?",
        "Segue o resumo da pauta de governança de TI discutida hoje com a coordenação e próximos encaminhamentos.",
        "Avisando que o backup semanal foi concluído sem erros no ambiente de homologação.",
        "Tudo certo com a entrega da documentação da API; qualquer ajuste adicional me avise por aqui.",
    ]
    rows = [{"texto": t, "rotulo": "phishing"} for t in phishing_msgs] + [
        {"texto": t, "rotulo": "legitimo"} for t in legit_msgs
    ]
    return pd.DataFrame(rows)


class TestDetectorSinais(unittest.TestCase):
    def test_detecta_multiplos_sinais_classicos(self):
        email = (
            "Prezado cliente, sua conta será bloqueada em 24 horas! "
            "Clique aqui http://bit.ly/verifica e informe sua senha e CPF."
        )
        sinais = [s["sinal"] for s in detector.detectar_sinais(email)]
        self.assertIn("Urgência / pressão", sinais)
        self.assertIn("Link suspeito ou encurtado", sinais)
        self.assertIn("Pedido de senha ou dados sensíveis", sinais)
        self.assertIn("Saudação genérica", sinais)

    def test_detecta_premio_e_cobranca(self):
        email_premio = "Parabéns, você ganhou um vale-compras no sorteio!"
        email_cobranca = "Evite juros: seu boleto será enviado para protesto."
        self.assertIn(
            "Prêmio ou oferta boa demais",
            [s["sinal"] for s in detector.detectar_sinais(email_premio)],
        )
        self.assertIn(
            "Cobrança com ameaça",
            [s["sinal"] for s in detector.detectar_sinais(email_cobranca)],
        )

    def test_email_legitimo_sem_sinais(self):
        email = "Bom dia, segue a ata da reunião de ontem e os prazos combinados."
        self.assertEqual(detector.detectar_sinais(email), [])


class TestPipelineEPrevisao(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.df = _mini_dataset()
        cls.modelo = detector.treinar(cls.df)

    def test_prever_estrutura_e_classificacao_phishing(self):
        email = (
            "Urgente: sua conta será bloqueada em 24 horas. "
            "Clique aqui http://bit.ly/alerta e informe sua senha."
        )
        res = detector.prever(email, self.modelo)
        self.assertEqual(res["rotulo"], "phishing")
        self.assertGreaterEqual(res["probabilidade_phishing"], 0.5)
        self.assertTrue(0.0 <= res["confianca"] <= 1.0)
        self.assertTrue(len(res["sinais"]) >= 2)
        self.assertIn("Não clique", res["recomendacao"])

    def test_prever_classificacao_legitimo(self):
        email = "Bom dia equipe, segue a ata da reunião e o cronograma da manutenção."
        res = detector.prever(email, self.modelo)
        self.assertEqual(res["rotulo"], "legitimo")
        self.assertEqual(res["sinais"], [])
        self.assertIn("Nenhum sinal de alerta", res["recomendacao"])

    def test_avaliar_retorna_metricas_esperadas(self):
        metricas = detector.avaliar(self.df)
        self.assertEqual(metricas["amostras"], len(self.df))
        self.assertTrue(0.0 <= metricas["acuracia"] <= 1.0)
        self.assertEqual(len(metricas["matriz_confusao"]), 2)
        self.assertEqual(len(metricas["matriz_confusao"][0]), 2)

    def test_carregar_dados_inexistente_lanca_erro_amigavel(self):
        caminho_fake = Path("dados/arquivo_que_nao_existe_teste.csv")
        with self.assertRaises(FileNotFoundError) as ctx:
            detector.carregar_dados(caminho_fake)
        self.assertIn("preparar_dados.py", str(ctx.exception))


if __name__ == "__main__":
    unittest.main()
