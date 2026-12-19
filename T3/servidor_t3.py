import multiprocessing as mp
import os
import sys
import time

from collections import Counter
from concurrent.futures import Future, ProcessPoolExecutor
from pathlib import Path
from queue import Queue, Empty
from threading import Thread

import numpy as np


PASTA_T3 = Path(__file__).resolve().parent
RAIZ = PASTA_T3.parent

sys.path.insert(0, str(RAIZ))

import tartaruga as t


MODELO_ONNX = (
    RAIZ / "T2" / "artefatos" / "tartaruga_int8.onnx"
)


# ============================================================
# Estado independente de cada processo
# ============================================================

_sessao = None
_nome_entrada = None


def inicializar_worker(threads, textos_aquecimento, prontos):

    global _sessao, _nome_entrada

    _sessao = t.sessao_onnx(
        str(MODELO_ONNX),
        threads=threads,
    )

    _nome_entrada = _sessao.get_inputs()[0].name

    for texto in textos_aquecimento:
        processar_lote([texto])

    prontos.put(os.getpid())


def processar_lote(textos):

    entrada = np.stack([
        t.preprocess_rapido(texto)
        for texto in textos
    ]).astype(np.float32)

    logits = _sessao.run(
        None,
        {_nome_entrada: entrada},
    )[0]

    return np.argmax(logits, axis=1).tolist()


def verificar_worker():
    return os.getpid()


# ============================================================
# Servidor concorrente
# ============================================================

class Servidor:

    def __init__(
        self,
        processos=1,
        threads=1,
        lote_max=1,
        timeout_ms=0.5,
        textos_aquecimento=(),
    ):

        self.processos = processos
        self.threads = threads
        self.lote_max = lote_max
        self.timeout_ms = timeout_ms

        self.fila = Queue()
        self.distribuicao_lotes = Counter()

        contexto = mp.get_context("spawn")
        self.prontos = contexto.Queue()

        self.pool = ProcessPoolExecutor(
            max_workers=processos,
            mp_context=contexto,
            initializer=inicializar_worker,
            initargs=(
                threads,
                list(textos_aquecimento),
                self.prontos,
            ),
        )

        # Inicialização dos processos antes da medição
        futuros = [
            self.pool.submit(verificar_worker)
            for _ in range(processos)
        ]

        for _ in range(processos):
            self.prontos.get(timeout=120)

        for futuro in futuros:
            futuro.result()

        self.despachante = Thread(
            target=self.despachar,
            daemon=True,
        )

        self.despachante.start()


    def responder(self, texto):

        futuro = Future()

        self.fila.put((
            texto,
            futuro,
            time.perf_counter(),
        ))

        return futuro.result()


    def despachar(self):

        while True:

            primeiro = self.fila.get()

            if primeiro is None:
                break

            lote = [primeiro]

            limite = (
                primeiro[2]
                + self.timeout_ms / 1000
            )

            # Formação de lote dinâmico
            while len(lote) < self.lote_max:

                restante = limite - time.perf_counter()

                if restante <= 0:
                    break

                try:
                    item = self.fila.get(
                        timeout=restante
                    )
                except Empty:
                    break

                if item is None:
                    self.fila.put(None)
                    break

                lote.append(item)

            textos = [item[0] for item in lote]

            self.distribuicao_lotes[len(lote)] += 1

            futuro_lote = self.pool.submit(
                processar_lote,
                textos,
            )

            futuro_lote.add_done_callback(
                lambda f, itens=lote:
                self.entregar(f, itens)
            )


    @staticmethod
    def entregar(futuro_lote, itens):

        try:
            predicoes = futuro_lote.result()

            for item, predicao in zip(
                itens, predicoes
            ):
                item[1].set_result(predicao)

        except Exception as erro:

            for item in itens:
                item[1].set_exception(erro)


    def fechar(self):

        self.fila.put(None)
        self.despachante.join()
        self.pool.shutdown(wait=True)
        self.prontos.close()


    def __enter__(self):
        return self


    def __exit__(self, *args):
        self.fechar()


# ============================================================
# Teste funcional
# ============================================================

if __name__ == "__main__":

    from concurrent.futures import ThreadPoolExecutor

    print("\n=== PREPARAÇÃO DO SISTEMA ===")

    b = t.Bancada().preparar(
        cache=str(RAIZ / "modelo.pt")
    )

    chamados = list(b.textos_teste)

    configuracoes = [
        (1, 1, 1),
        (2, 1, 1),
        (4, 1, 1),
        (4, 1, 2),
    ]

    referencia = None

    for processos, threads, lote in configuracoes:

        print(
            f"\nProcessos: {processos} | "
            f"Threads: {threads} | "
            f"Lote máximo: {lote}"
        )

        with Servidor(
            processos=processos,
            threads=threads,
            lote_max=lote,
            timeout_ms=0.5,
            textos_aquecimento=chamados[100:120],
        ) as servidor:

            with ThreadPoolExecutor(
                max_workers=16
            ) as clientes:

                predicoes = list(
                    clientes.map(
                        servidor.responder,
                        chamados[:100],
                    )
                )

            if referencia is None:
                referencia = predicoes

            alteradas = sum(
                a != b
                for a, b in zip(
                    referencia, predicoes
                )
            )

            print("Respostas recebidas:", len(predicoes))
            print("Predições alteradas:", alteradas)
            print(
                "Distribuição dos lotes:",
                dict(servidor.distribuicao_lotes),
            )

    print("\nTeste funcional concluído.")