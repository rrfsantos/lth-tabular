# Roda uma configuração e salva um JSON em results/.
# Uso: python scripts/run.py configs/exemplo.yaml

import json
import sys
from pathlib import Path

import yaml


def main(caminho_config):
    config = yaml.safe_load(Path(caminho_config).read_text(encoding="utf-8"))
    print("Configuração:", json.dumps(config, ensure_ascii=False))
    raise NotImplementedError("Ligar aqui data.py, models.py, pruning/imp.py e train.py")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit("Uso: python scripts/run.py configs/<arquivo>.yaml")
    main(sys.argv[1])
