# Leitor de Matrículas 🚗🔍

Pipeline de 2 passos para leitura de matrículas europeias, com suporte específico para **matrículas portuguesas** (formatos `AA-00-00`, `00-00-AA`, `00-AA-00`, `AA-00-AA`).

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
5. **Formatador PT** — valida e formata para matrícula portuguesa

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
