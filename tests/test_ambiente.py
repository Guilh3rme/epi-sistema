import json
import os
import subprocess
import sys
from pathlib import Path

import pytest

from epi import ambiente
from epi.ambiente import configurar_ultralytics, registrar


def test_registrar_grava_json(tmp_path):
    info = registrar(tmp_path / "ambiente", semente=7)

    arquivos = list((tmp_path / "ambiente").glob("*.json"))
    assert len(arquivos) == 1
    assert json.loads(arquivos[0].read_text(encoding="utf-8")) == info
    assert info["semente"] == 7
    assert info["ultralytics"] and info["torch"]
    assert (info["gpu"] is not None) == info["cuda_disponivel"]


def test_ultralytics_grava_dentro_do_projeto(tmp_path, monkeypatch):
    monkeypatch.setenv("YOLO_CONFIG_DIR", "")  # restaurado ao fim do teste
    configurar_ultralytics(tmp_path)

    codigo = (
        "from ultralytics.utils import DATASETS_DIR, SETTINGS; "
        "from ultralytics.utils.events import events; "
        "assert SETTINGS['sync'] is False and not events.enabled; print(DATASETS_DIR)"
    )
    saida = subprocess.run([sys.executable, "-c", codigo], capture_output=True, text=True, check=True)
    assert Path(saida.stdout.strip().splitlines()[-1]) == tmp_path / "data"


@pytest.mark.skipif(os.name != "nt", reason="só o Windows ignora maiúsculas no caminho")
def test_caminho_com_outra_caixa_e_o_mesmo(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "ultralytics", object())  # já importado
    monkeypatch.setenv("YOLO_CONFIG_DIR", str(tmp_path / "runs" / ".ultralytics").swapcase())
    monkeypatch.setattr(subprocess, "run", lambda *a, **k: None)
    configurar_ultralytics(tmp_path)


def test_kaggle_nao_e_confundido_com_colab(tmp_path, monkeypatch):
    monkeypatch.setenv("COLAB_RELEASE_TAG", "x")
    monkeypatch.setattr(ambiente, "KAGGLE_ENTRADA", tmp_path / "ausente")
    assert ambiente.em_colab() and not ambiente.em_kaggle()
    monkeypatch.setattr(ambiente, "KAGGLE_ENTRADA", tmp_path)
    assert ambiente.em_kaggle() and not ambiente.em_colab()
