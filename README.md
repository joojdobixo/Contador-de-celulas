# Contador de Células

Aplicativo em Python que conta e mede células em imagens de microscopia usando conceitos de Cálculo III: gradiente, campos escalares, pontos críticos e integral dupla.

Projeto de Extensão da disciplina **Cálculo III (DIN00018)**, Departamento Acadêmico de Ciência da Computação (DACC), Fundação Universidade Federal de Rondônia (UNIR), semestre 2026.2.

> **Uso educacional.** Esta ferramenta é demonstrativa e não deve ser usada para diagnóstico médico.

- Vídeo de demonstração: [Google Drive](https://drive.google.com/file/d/1riBwz6PxH7RVaIHIw56AAj3Fi4F-s8ug/view?usp=sharing)

![Painel de etapas gerado pelo aplicativo](docs/painel_etapas_exemplo.png)

*Painel gerado pelo botão **Ver etapas** em uma imagem real de hemácias: original, bordas, células preenchidas, mapa de distâncias, resultado numerado e histograma das áreas.*

## O que o programa faz

Você abre uma imagem de células e o programa devolve:

- o **número de células**, inclusive de células encostadas umas nas outras;
- a **área de cada célula** (em pixels) e a área média, mínima e máxima;
- uma imagem com as fronteiras desenhadas e as células numeradas;
- um painel com as etapas do processamento, que pode ser salvo em PNG.

## Como funciona

A imagem em tons de cinza é tratada como uma função f(x, y) que dá o brilho de cada ponto. O processamento tem seis passos:

| Etapa | O que faz | Conceito de Cálculo |
|---|---|---|
| 1. Preparar | Converte para cinza e suaviza o ruído com um filtro gaussiano | Convolução (integral discretizada) |
| 2. Bordas | Mede a variação de brilho entre pixels vizinhos e marca as bordas (Canny com limiares automáticos) | Vetor gradiente, derivadas parciais |
| 3. Preencher | Fecha pequenas falhas nos contornos e preenche o interior | Região delimitada por curva fechada |
| 4. Centros | Calcula, para cada ponto, a distância até o fundo e procura os picos desse mapa | Campo escalar, máximos locais (pontos críticos) |
| 5. Separar | Watershed: cada região cresce a partir do seu centro e a fronteira fica onde duas regiões se encontram | Superfície com vales e cristas |
| 6. Medir | Conta as regiões e soma os pixels de cada uma | Integral dupla discretizada |

As duas equações centrais:

$$\nabla f(x,y)=\left(\frac{\partial f}{\partial x},\,\frac{\partial f}{\partial y}\right),\qquad A_i=\iint_{R_i}dA\approx\sum_{p\in R_i}1$$

Os limiares do Canny são calculados automaticamente a partir da própria imagem (método de Otsu sobre o módulo do gradiente), e não precisam de ajuste manual.

## Instalação

**Requisitos:** Python 3 instalado (com a opção *Add Python to PATH* marcada no instalador). O Tkinter já vem junto com o Python no Windows.

1. Baixe o repositório (botão **Code > Download ZIP**) e extraia **todos** os arquivos na mesma pasta. Não rode de dentro do ZIP.
2. Instale as bibliotecas:

```bash
pip install -r requirements_app.txt
```

## Como usar

### Opção 1: aplicativo com janela (sem terminal)

No Windows, dê duplo clique em `iniciar_app.bat`. Ele instala as bibliotecas e abre o aplicativo.

Pelo terminal, o equivalente é:

```bash
python app_contador.py
```

Na janela:

1. Clique em **Abrir imagem** e escolha a foto.
2. Clique em **Contar células**.
3. Se o resultado não ficar bom, mexa nos controles e conte de novo.
4. Clique em **Ver etapas** para ver o painel do processamento, e em **Salvar resultado** para gravar a imagem numerada.

Imagens maiores que 1600 pixels no lado maior são reduzidas automaticamente.

### Os cinco controles

| Controle | O que muda | Quando mexer |
|---|---|---|
| Suavização (sigma) | Quanto ruído é apagado antes de procurar bordas | Imagem granulada: aumente |
| Janela do centro | Vizinhança em que um ponto precisa ser o máximo do mapa de distâncias para ser centro de célula | Células grandes: aumente. Contando células a mais: aumente. Perdendo células pequenas: diminua |
| Distância mínima da borda | Ignora centros muito perto da borda | Contando células a mais: aumente |
| Área mínima (px²) | Descarta regiões pequenas demais | Sujeira sendo contada: aumente |
| Fechamento do contorno | Tamanho das falhas de contorno que são fechadas antes do preenchimento | Células com contorno incompleto ficam sem número: aumente |

Valores padrão: sigma 1,4; janela 15; distância mínima 4; área mínima 50; fechamento 5.

Os valores ideais **dependem do tamanho das células na imagem**. Por exemplo, em uma imagem grande de hemácias (cerca de 1600 pixels de largura, células de uns 120 pixels), os valores sigma 2,0, janela 41, distância mínima 8, área mínima 500 e fechamento 15 funcionaram bem.

### Opção 2: gerar um executável (.exe)

Para levar o programa a um computador sem Python, dê duplo clique em `criar_exe.bat`. Depois de alguns minutos, o arquivo `dist/ContadorDeCelulas.exe` é criado e abre sem terminal. O Windows Defender pode reclamar de executáveis gerados pelo PyInstaller; basta permitir a execução.

### Opção 3: scripts de demonstração

Estes scripts usam o Matplotlib (`pip install -r requirements.txt`) e geram imagens de teste sintéticas se você não informar uma imagem:

```bash
python demo_contador.py              # contador completo, imagem sintética
python demo_contador.py imagem.jpg   # contador com uma imagem sua
python demo_bordas.py                # só a detecção de bordas, comparada com o Sobel simples
```

Eles salvam `contagem_resultado.png`, `contagem_pipeline.png`, `bordas_comparacao.png` e `bordas_resultado.png` na pasta.

## Resultados

![Comparação de métodos de borda em imagem sintética](docs/bordas_comparacao.png)

**Detecção de bordas (imagens sintéticas).** Medimos a qualidade das bordas com o F1 (uma nota de 0 a 1 que combina precisão e revocação), comparando com as bordas exatas:

| Ruído adicionado | F1 do Sobel com limiar fixo | F1 do Canny com limiares automáticos |
|---|---|---|
| 0 | 1,00 | 1,00 |
| 8 | 0,74 | 1,00 |
| 20 | 0,15 | 1,00 |
| 35 | 0,13 | 1,00 |

**Contagem em imagens reais de sangue.** Foram testadas quatro imagens. Em uma delas (hemácias bem separadas), usamos como referência um método simples baseado em cor, que deu 66 células. Com os parâmetros padrão o programa achou 60 delas, e com os parâmetros ajustados achou as 66, contando 72 no total. Nas outras três imagens, as células coladas foram separadas, mas algumas células cortadas pela borda ficaram de fora, e plaquetas e glóbulos brancos foram contados junto.

## Limitações

- Os parâmetros foram ajustados olhando as próprias imagens de teste, então **o erro em imagens novas ainda não foi medido**. Os resultados também não foram comparados com uma contagem manual feita por especialista.
- Os valores dos controles mudam de uma imagem para outra.
- O programa não distingue tipos de célula: plaquetas, glóbulos brancos e hemácias deformadas podem ser contados junto com as hemácias.
- Em imagens pequenas com células grandes, parte das células cortadas pela borda pode ficar de fora.
- Células muito sobrepostas e com a mesma intensidade não geram borda entre si e podem ser contadas como uma só.

**Próximos passos:** validar com bancos abertos de imagens de microscopia, medir o erro contra uma contagem manual, escolher os parâmetros automaticamente a partir do tamanho das células, classificar os tipos de célula e converter pixels em unidades reais.

## Estrutura do repositório

| Arquivo | Para que serve |
|---|---|
| `app_contador.py` | Janela do aplicativo |
| `contador_celulas.py` | Junta bordas, centros, separação e contagem |
| `bordas_celulas.py` | Detecção de bordas (gradiente e Canny automático) |
| `celulas_watershed.py` | Watershed e medição da área de cada célula |
| `demo.py` | Gera a imagem sintética de teste |
| `demo_bordas.py` | Demonstração e comparação dos métodos de borda |
| `demo_contador.py` | Demonstração do contador completo |
| `iniciar_app.bat` | Abre o aplicativo com duplo clique (Windows) |
| `criar_exe.bat` | Gera o executável (Windows) |
| `requirements_app.txt` | Bibliotecas do aplicativo |
| `requirements.txt` | Bibliotecas dos scripts de demonstração |

Os módulos dependem uns dos outros, então todos os arquivos `.py` precisam ficar na mesma pasta.

## Referências

- GUIDORIZZI, H. L. *Um Curso de Cálculo*. Vol. 2 e 3. 5. ed. Rio de Janeiro: LTC, 2002.
- STEWART, J. *Cálculo*. Vol. 2. 8. ed. São Paulo: Cengage Learning, 2016.
- CANNY, J. A computational approach to edge detection. *IEEE Transactions on Pattern Analysis and Machine Intelligence*, v. 8, n. 6, p. 679-698, 1986.
- OTSU, N. A threshold selection method from gray-level histograms. *IEEE Transactions on Systems, Man, and Cybernetics*, v. 9, n. 1, p. 62-66, 1979.
- MEYER, F. Topographic distance and watershed lines. *Signal Processing*, v. 38, n. 1, p. 113-125, 1994.
- BRADSKI, G. The OpenCV Library. *Dr. Dobb's Journal of Software Tools*, 2000.

## Autores

- **Jhonny Almeida da Silva**
- **João Gabriel de Passos Barbosa**

Docente responsável: Prof. Esp. Rodrigo Duarte de Oliveira Tolêdo. Ação de Extensão: *Aplicação do Cálculo como Ferramenta Computacional*, DACC/UNIR, 2026.2.
