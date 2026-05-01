# Leitor de Matrículas 🚗🛞🔍

Pipeline de 2 passos para leitura de matrículas de veículos e reboques (galeras),
com suporte para **matrículas portuguesas e espanholas**.

## Formatos Suportados

### 🇵🇹 Portugal

| Tipo | Formato | Exemplo |
|---|---|---|
| Veículos ligeiros 🚗 | `AA-00-AA` | `41-ZM-71` |
| | `00-AA-00` | `57-49-VP` |
| | `00-00-AA` | (reboques/motas) |
| | `AA-00-00` | |
| Galeras (reboques) 🛞 | `AA-NNNNNN` (1-2 letras + 1-6 nums) | `L-188483` |
| | `AN-NNNNNN` | `AN-123456` |

#### Códigos de Distrito (Galeras)

| Código | Distrito / Região |
|---|---|
| A | Ponta Delgada (Açores) |
| AN | Angra do Heroísmo (Açores) |
| AV | Aveiro |
| BE | Beja |
| BN | Bragança |
| BR | Braga |
| C | Coimbra |
| CB | Castelo Branco |
| E | Évora |
| FA | Faro |
| G | Guarda |
| H | Horta (Açores) |
| L | Lisboa |
| LE | Leiria |
| M | Funchal (Madeira) |
| P | Porto |
| SA | Santarém |
| SE | Setúbal |
| VC | Viana do Castelo |
| VI | Viseu |
| VR | Vila Real |

### 🇪🇸 Espanha

| Tipo | Formato | Exemplo |
|---|---|---|
| Moderno | `L-000000` (letra + 6 números) | `M-123456` |
| Antigo | `0000-XXX` (4 números + 3 letras) | `1234-BCD` |

## Arquitetura

```
Imagem → YOLO COCO (veículo) → Crop → YOLO fine-tuned (matrícula) → Crop → PaddleOCR → Formatador PT
                                                                              ↓
                                                                   EasyOCR / Tesseract (fallback)
```

1. **YOLO COCO** — deteta veículos (carro, mota, camião, autocarro)
2. **YOLO fine-tuned** — deteta matrícula dentro do veículo (`morsetechlab/yolov11-license-plate-detection`)
3. **PaddleOCR** — reconhecimento de texto (primário)
4. **EasyOCR + Tesseract** — fallback se PaddleOCR falhar
5. **Formatador inteligente** — valida e identifica automaticamente o formato

### Sistema de Votação por Carácter
Vários OCRs contribuem para decidir cada carácter da matrícula, com pesos
diferenciados para letras vs números conforme o formato esperado.

### Correção de Ambiguidades por Contexto
- Caracteres ambíguos (`1`↔`L`, `0`↔`O`, `8`↔`B`, etc.) são resolvidos
  conforme a posição no formato (letra vs número)
- Ruído no início/fim é limpo automaticamente
- Grupos mistos usam pesos para preferir o tipo esperado

## Instalação

```bash
pip install ultralytics easyocr paddlepaddle paddleocr opencv-python numpy
```

Faz download do modelo YOLO para matrículas:
```bash
mkdir -p weights
# Download de https://huggingface.co/morsetechlab/yolov11-license-plate-detection
# Guardar como weights/license-plate-finetune-v1l.pt
```

## Uso

```bash
# Ler uma imagem
python3 plate_reader.py foto.jpg

# Modo câmara em tempo real
python3 plate_reader.py --cam
```

Os resultados são guardados em `output/` com imagens de deteção e crops processados.

## Modelos

- **YOLO COCO** — `yolo11n.pt` (download automático ao primeiro uso)
- **YOLO Matrículas** — `weights/license-plate-finetune-v1l.pt` (~48MB)
- **PaddleOCR** — `PP-OCRv4` (download automático ao primeiro uso)
