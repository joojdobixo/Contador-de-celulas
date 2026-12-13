"""
Contador de células com bordas melhoradas.
Projeto de Extensão - Cálculo III (DIN00018) | UNIR/DACC 2026.2

Pipeline:
  bordas (gradiente + Canny automático)  ->  máscara das células preenchidas
  -> distance transform -> watershed -> contagem e área

A diferença para a primeira versão: a máscara das células agora vem das
BORDAS (gradiente), e não de um threshold de Otsu na imagem. Assim o
contador herda a detecção de bordas melhorada.

Precisa dos arquivos bordas_celulas.py e celulas_watershed.py na mesma pasta.
"""

import cv2
import numpy as np

from bordas_celulas import detectar_bordas, carregar_cinza
from celulas_watershed import (
    aplicar_watershed,
    contar_e_medir,
)


def mascara_das_bordas(bordas, fechamento=5):
    """Transforma as bordas em regiões preenchidas (as células).

    1. Fecha pequenas falhas no contorno.
    2. Acha os contornos externos e preenche o interior de cada um.
    """
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (fechamento, fechamento))
    fechadas = cv2.morphologyEx(bordas, cv2.MORPH_CLOSE, k)
    contornos, _ = cv2.findContours(
        fechadas, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    mascara = np.zeros_like(bordas)
    cv2.drawContours(mascara, contornos, -1, 255, thickness=cv2.FILLED)
    return mascara


def marcadores_por_picos(mascara, janela=15, dist_min=4):
    """Um marcador por célula, achando os PICOS do distance transform.

    O distance transform é um campo escalar d(x, y). O centro de cada célula
    é um máximo local dele (ponto crítico). Um pixel é pico se ele é o maior
    valor da sua vizinhança (`janela`) e fica a pelo menos `dist_min` pixels
    da borda. Isso acha também células pequenas ao lado de células grandes,
    o que um limiar global (fração do máximo) não consegue.
    """
    dist = cv2.distanceTransform(mascara, cv2.DIST_L2, 5)
    k = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (janela, janela))
    picos = (dist == cv2.dilate(dist, k)) & (dist > dist_min)
    picos = cv2.dilate(picos.astype(np.uint8) * 255, np.ones((3, 3), np.uint8))

    fundo_certo = cv2.dilate(mascara, np.ones((3, 3), np.uint8), iterations=3)
    desconhecido = cv2.subtract(fundo_certo, picos)

    _, marcadores = cv2.connectedComponents(picos)
    marcadores = marcadores + 1          # fundo = 1; 0 fica para o watershed
    marcadores[desconhecido == 255] = 0
    return marcadores, dist


def desenhar_numerado(img, resultado_ws, celulas):
    """Desenha as fronteiras em vermelho e numera as células de 1 a N."""
    saida = img.copy()
    saida[resultado_ws == -1] = (0, 0, 255)
    for n, c in enumerate(celulas, start=1):
        m = np.uint8(resultado_ws == c["rotulo"]) * 255
        M = cv2.moments(m)
        if M["m00"] > 0:
            cx, cy = int(M["m10"] / M["m00"]), int(M["m01"] / M["m00"])
            cv2.putText(saida, str(n), (cx - 10, cy + 6),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0), 2)
    return saida


def contar_celulas(caminho_imagem, sigma=1.4, janela=15, dist_min=4,
                   area_minima=50, margem=None, area_relativa=0.15,
                   excluir_borda=False, fechamento=5):
    """Executa tudo e devolve a imagem final, as medidas e as estatísticas.

    margem         (px; padrão = 10% da imagem) acrescenta uma moldura de fundo em volta da imagem, para que
                   células cortadas pela borda tenham contorno fechado.
    area_relativa  descarta regiões menores que essa fração da área mediana
                   (lascas do watershed, plaquetas, sujeira).
    excluir_borda  se True, não conta células tocando a borda da imagem.
    """
    img0, _ = carregar_cinza(caminho_imagem)
    h0, w0 = img0.shape[:2]
    if margem is None:  # proporcional ao tamanho: cobre células grandes cortadas
        margem = max(20, int(0.1 * max(h0, w0)))
    # espelha a imagem na moldura: uma célula cortada pela borda ganha um
    # contorno fechado, sem criar uma linha falsa no limite da imagem
    img = cv2.copyMakeBorder(img0, margem, margem, margem, margem,
                             cv2.BORDER_REFLECT)

    b = detectar_bordas(img, sigma=sigma)
    mascara = mascara_das_bordas(b["bordas"], fechamento)
    marcadores, dist = marcadores_por_picos(mascara, janela, dist_min)
    resultado_ws = aplicar_watershed(img, marcadores)
    celulas = contar_e_medir(resultado_ws, area_minima)

    # só valem células que estão (em boa parte) dentro da imagem original;
    # as cópias espelhadas que ficam inteiras na moldura são descartadas
    interior = np.zeros(resultado_ws.shape, bool)
    interior[margem:margem + h0, margem:margem + w0] = True
    visiveis = []
    for c in celulas:
        reg = resultado_ws == c["rotulo"]
        total = int(reg.sum())
        dentro = int((reg & interior).sum())
        if total == 0 or dentro / total < 0.4:
            continue
        c["area_px2"] = dentro              # área apenas da parte visível
        c["toca_borda"] = bool((reg & ~interior).any())
        visiveis.append(c)
    celulas = visiveis

    # descarta lascas muito pequenas em relação à célula típica
    inteiras = [c["area_px2"] for c in celulas if not c["toca_borda"]]
    if inteiras:
        mediana = float(np.median(inteiras))
        celulas = [c for c in celulas
                   if c["toca_borda"] or c["area_px2"] >= area_relativa * mediana]
    if excluir_borda:
        celulas = [c for c in celulas if not c["toca_borda"]]

    saida = desenhar_numerado(img, resultado_ws, celulas)[margem:margem + h0, margem:margem + w0]

    # a área de uma célula cortada inclui parte espelhada: fica fora das médias
    areas = [c["area_px2"] for c in celulas if not c["toca_borda"]] or \
            [c["area_px2"] for c in celulas]
    estatisticas = {
        "num_celulas": len(celulas),
        "num_tocando_borda": sum(c["toca_borda"] for c in celulas),
        "area_media_px2": float(np.mean(areas)) if areas else 0.0,
        "area_desvio_px2": float(np.std(areas)) if areas else 0.0,
        "area_min_px2": float(np.min(areas)) if areas else 0.0,
        "area_max_px2": float(np.max(areas)) if areas else 0.0,
    }

    rec = lambda a: a[margem:margem + h0, margem:margem + w0]
    return {
        "saida": saida,
        "celulas": celulas,
        "estatisticas": estatisticas,
        "bordas": rec(b["bordas"]),
        "mascara": rec(mascara),
        "distancia": rec(dist),
        "original": img0,
    }
