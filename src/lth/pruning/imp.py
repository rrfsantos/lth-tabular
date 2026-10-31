# Poda iterativa por magnitude com reset para theta_0 (Frankle e Carbin, 2019).
# Tarefa: "MLP e poda iterativa com reset num conjunto" (semana 1).
#
# Laço:
#   1. guardar theta_0 da rede nova;
#   2. treinar com a máscara atual (aplicar_mascara a cada passo);
#   3. podar por magnitude os pesos finais (podar_por_magnitude);
#   4. voltar os pesos para theta_0 e repetir.
# Cada rodada salva um JSON em results/ e a máscara em checkpoints/, para retomar no Colab.


def rodar_imp(config):
    raise NotImplementedError("Implementar na semana 1")
