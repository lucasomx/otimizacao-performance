from pathlib import Path
import subprocess
import sys
import tempfile

PASTA = Path(__file__).resolve().parent
ORIGINAL = PASTA / "carga_t3.py"

codigo = ORIGINAL.read_text(encoding="utf-8")

for seed in (43, 44, 45):
    print(f"\n{'=' * 50}", flush=True)
    print(f"REPETIÇÃO — SEED {seed}", flush=True)
    print("=" * 50, flush=True)

    adaptado = codigo.replace(
        "taxas = [400, 800, 1000, 1200, 1600]",
        "taxas = [800, 1000]",
    ).replace(
        'prefixo = "complementar"',
        f'prefixo = "estabilidade_{seed}"',
    ).replace(
        "seed=SEED,",
        f"seed={seed},",
    ).replace(
        '"seed": SEED,',
        f'"seed": {seed},',
    )

    if 'prefixo = "complementar"' in adaptado or (
        f'prefixo = "estabilidade_{seed}"' not in adaptado
        or "taxas = [800, 1000]" not in adaptado
        or f"seed={seed}," not in adaptado
        or f'"seed": {seed},' not in adaptado
    ):
        raise RuntimeError("Confira o código de carga_t3.py")

    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".py",
        dir=PASTA,
        encoding="utf-8",
        delete=False,
    ) as arquivo:
        arquivo.write(adaptado)
        caminho = Path(arquivo.name)

    try:
        subprocess.run(
            [sys.executable, str(caminho), "--complementar"],
            check=True,
        )
    finally:
        caminho.unlink(missing_ok=True)

print("\nVerificação de estabilidade concluída.")