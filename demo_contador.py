"""
Demo do contador de células (bordas melhoradas + watershed).

    python demo_contador.py                # imagem sintética
    python demo_contador.py imagem.jpg     # imagem real

Parâmetros para calibrar em imagens reais (em contador_celulas.py):
    sigma       suavização antes do gradiente (mais ruído -> maior)
    janela      tamanho da vizinhança para achar o centro de cada célula
    dist_min    descarta centros muito perto da borda (ruído)
    area_minima descarta regiões pequenas demais
"""

import sys
import cv2
import matplotlib.pyplot as plt

from contador_celulas import contar_celulas
from demo import gerar_imagem_sintetica


def main():
    caminho = sys.argv[1] if len(sys.argv) > 1 else gerar_imagem_sintetica()
    r = contar_celulas(caminho)
    e = r["estatisticas"]

    print(f"Células contadas: {e['num_celulas']}")
    print(f"Área média: {e['area_media_px2']:.1f} px²  (desvio {e['area_desvio_px2']:.1f})")
    print(f"Área mínima/máxima: {e['area_min_px2']:.0f} / {e['area_max_px2']:.0f} px²")

    cv2.imwrite("contagem_resultado.png", r["saida"])

    fig, ax = plt.subplots(2, 3, figsize=(15, 9))
    ax[0, 0].imshow(cv2.cvtColor(r["original"], cv2.COLOR_BGR2RGB)); ax[0, 0].set_title("1. Original")
    ax[0, 1].imshow(r["bordas"], cmap="gray");                       ax[0, 1].set_title("2. Bordas (Canny automático)")
    ax[0, 2].imshow(r["mascara"], cmap="gray");                      ax[0, 2].set_title("3. Células preenchidas")
    ax[1, 0].imshow(r["distancia"], cmap="jet");                     ax[1, 0].set_title("4. Distance transform")
    ax[1, 1].imshow(cv2.cvtColor(r["saida"], cv2.COLOR_BGR2RGB));    ax[1, 1].set_title(f"5. Resultado: {e['num_celulas']} células")
    ax[1, 2].hist([c["area_px2"] for c in r["celulas"]], bins=10, color="steelblue", edgecolor="black")
    ax[1, 2].set_title("6. Histograma de áreas")
    ax[1, 2].set_xlabel("Área (px²)"); ax[1, 2].set_ylabel("Células")
    for a in ax.flat[:5]:
        a.axis("off")
    plt.tight_layout()
    plt.savefig("contagem_pipeline.png", dpi=150)
    print("Salvos: contagem_resultado.png e contagem_pipeline.png")


if __name__ == "__main__":
    main()
