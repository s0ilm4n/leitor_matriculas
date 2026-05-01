# Leitor de Matrículas 🚗🛞🔍

Pipeline de 2 passos para leitura de matrículas de veículos e reboques (galeras),
com suporte específico para **matrículas portuguesas**.

## Formatos Suportados

### Veículos Ligeiros 🚗
- `AA-00-00`, `00-00-AA`, `00-AA-00`, `AA-00-AA`

### Galeras (Reboques) 🛞
- `AA-NNNNNN` — 1-2 letras (código de distrito) + 1-6 números
- Códigos de distrito: `A`, `AV`, `BE`, `BN`, `BR`, `C`, `CB`, `FA`, `G`, `L`, `LE`, `P`, `PT`, `SA`, `SE`, `VC`, `VI`, `VR`

## Arquitetura

```
Imagem → YOLO COCO (veículo) → Crop → YOLO fine-tuned (matrícula) → Crop → PaddleOCR → Formatador PT
                                                                              ↓
                                                                   EasyOCR / Tesseract (fallback)
```

1. **YOLO COCO** — deteta veículos (carro, mota, camião, autocarro)
2. **YOLO fine-tuned** — deteta matrícula dentro do veículo (`morsetechlab/yolov11-license-plate-detection`)
3. **PaddleOCR** — reconhecimento de texto (primário, >0.99 confiança)
4. **EasyOCR + Tesseract** — fallback se PaddleOCR falhar
5. **Formatador PT** — valida e formata para matrícula portuguesa (ligeiro ou galera)

O formatador deteta automaticamente se é veículo ligeiro ou galera com base na
estrutura do texto lido e na lista de códigos de distrito.

### Correção de Ambiguidades
- `1` → `L` (em contexto de letras)
- `0` → `O` (em contexto de letras)
- `B` → mantém-se como letra (não é convertido para `8` em grupos mistos)
- Caracteres de ruído no início/fim são limpos automaticamente
- Grupos mistos (1 letra + 1 número) usam pesos para preferir o tipo esperado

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

## Modelos

- **YOLO COCO** — `yolo11n.pt` (download automático)
- **YOLO Matrículas** — `weights/license-plate-finetune-v1l.pt` (48MB)
- **PaddleOCR** — `PP-OCRv4` (download automático ao primeiro uso)
