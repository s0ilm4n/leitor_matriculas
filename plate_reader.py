#!/usr/bin/env python3
"""
Leitor de Matrículas v2 — Pipeline em 2 passos:
  1. YOLO COCO → deteta veículo → crop
  2. YOLO Matrículas → deteta matrícula no crop → crop
  3. Tesseract → OCR na matrícula

Uso:
    python3 plate_reader.py imagem.jpg
    python3 plate_reader.py          # imagem de teste
    python3 plate_reader.py --cam    # câmara em tempo real
"""

import sys, os, argparse
import cv2
import numpy as np
import pytesseract
import re
from pathlib import Path

# ─── Caminhos dos modelos ───
MODEL_DIR = Path(__file__).parent / "weights"
MODEL_COCO = "yolo11n.pt"  # faz download automático
MODEL_PLATE = MODEL_DIR / "license-plate-finetune-v1l.pt"

# ─── Singleton models ───
_coco = None
_plate = None

def get_coco():
    global _coco
    if _coco is None:
        from ultralytics import YOLO
        _coco = YOLO(MODEL_COCO)
    return _coco

def get_plate():
    global _plate
    if _plate is None:
        from ultralytics import YOLO
        if not MODEL_PLATE.exists():
            print(f"⚠️  Modelo matrículas não encontrado: {MODEL_PLATE}")
            return None
        _plate = YOLO(str(MODEL_PLATE))
    return _plate


# Classes de veículos no COCO
VEICULOS_COCO = {2: 'carro', 3: 'mota', 5: 'autocarro', 7: 'camiao'}


def pipeline_2passos(img_rgb):
    """
    Pipeline completo:
      1. YOLO COCO → deteta veículos
      2. Para cada veículo → YOLO matrículas → deteta matrícula
      3. Retorna crops de matrícula + info
    """
    result = []

    # ── Passo 1: Detetar veículos ──
    coco = get_coco()
    veiculos = []
    results = coco(img_rgb, conf=0.3, verbose=False)
    for r in results:
        boxes = r.boxes
        if boxes is None:
            continue
        for b in boxes:
            cls = int(b.cls[0])
            if cls not in VEICULOS_COCO:
                continue
            x1, y1, x2, y2 = map(int, b.xyxy[0])
            conf = float(b.conf[0])
            veiculos.append((cls, conf, (x1, y1, x2, y2)))

    if not veiculos:
        # Fallback: imagem inteira como veículo
        h, w = img_rgb.shape[:2]
        veiculos.append((-1, 1.0, (0, 0, w, h)))

    # ── Passo 2: Para cada veículo, detetar matrícula ──
    plate_model = get_plate()

    for cls_id, veh_conf, (vx1, vy1, vx2, vy2) in veiculos:
        veh_crop = img_rgb[vy1:vy2, vx1:vx2]
        vw = vx2 - vx1
        vh = vy2 - vy1

        if plate_model:
            results = plate_model(veh_crop, conf=0.2, verbose=False)
            for r in results:
                boxes = r.boxes
                if boxes is None:
                    continue
                for b in boxes:
                    px1, py1, px2, py2 = map(int, b.xyxy[0])
                    conf = float(b.conf[0])
                    pw, ph = px2 - px1, py2 - py1
                    if pw < 20 or ph < 8:
                        continue
                    # Coordenadas na imagem original
                    ox1, oy1 = vx1 + px1, vy1 + py1
                    ow, oh = pw, ph
                    plate_crop = img_rgb[oy1:oy1+oh, ox1:ox1+ow]
                    veiculo_nome = VEICULOS_COCO.get(cls_id, 'desconhecido') if cls_id > 0 else 'fullframe'
                    result.append({
                        'metodo': 'yolo_2passos',
                        'confianca': conf,
                        'veiculo': veiculo_nome,
                        'veiculo_conf': veh_conf,
                        'bbox': (ox1, oy1, ow, oh),
                        'crop': plate_crop,
                    })

        if result:
            continue  # já detetámos matrícula neste veículo

        # ── Passo 2b: Fallback por contornos no veículo ──
        veh_gray = cv2.cvtColor(veh_crop, cv2.COLOR_RGB2GRAY)
        candidatos = _extrair_contornos(veh_gray)
        for x, y, w, h in candidatos:
            ox1, oy1 = vx1 + x, vy1 + y
            plate_crop = img_rgb[oy1:oy1+h, ox1:ox1+w]
            veiculo_nome = VEICULOS_COCO.get(cls_id, 'desconhecido') if cls_id > 0 else 'fullframe'
            result.append({
                'metodo': 'contornos',
                'confianca': 0.0,
                'veiculo': veiculo_nome,
                'veiculo_conf': veh_conf,
                'bbox': (ox1, oy1, w, h),
                'crop': plate_crop,
            })

    # Ordenar por confiança
    result.sort(key=lambda d: d['confianca'], reverse=True)
    return result


def _extrair_contornos(gray):
    """Extrai candidatos a matrícula por contornos OpenCV."""
    candidatos = []

    for scale in [1.0]:
        img = gray if scale == 1.0 else cv2.resize(gray, None, fx=scale, fy=scale)
        clahe = cv2.createCLAHE(clipLimit=3.0, tileGridSize=(8, 8))
        enhanced = clahe.apply(img)
        blurred = cv2.GaussianBlur(enhanced, (5, 5), 0)

        for low, high in [(30, 150), (50, 200)]:
            edges = cv2.Canny(blurred, low, high)
            kernel = cv2.getStructuringElement(cv2.MORPH_RECT, (3, 3))
            dilated = cv2.dilate(edges, kernel, iterations=2)
            contornos, _ = cv2.findContours(dilated, cv2.RETR_EXTERNAL,
                                             cv2.CHAIN_APPROX_SIMPLE)
            for cnt in contornos:
                x, y, w, h = cv2.boundingRect(cnt)
                if scale != 1.0:
                    x, y, w, h = [int(v / scale) for v in (x, y, w, h)]
                if h < 8 or w < 30:
                    continue
                aspect = w / h
                if 1.8 < aspect < 7.0:
                    candidatos.append((x, y, w, h))

    # Remover duplicados
    unicos = []
    for c in candidatos:
        x1, y1, w1, h1 = c
        duplicado = False
        for u in unicos:
            x2, y2, w2, h2 = u
            ix1, iy1 = max(x1, x2), max(y1, y2)
            ix2, iy2 = min(x1 + w1, x2 + w2), min(y1 + h1, y2 + h2)
            if ix2 > ix1 and iy2 > iy1:
                area_inter = (ix2 - ix1) * (iy2 - iy1)
                area_c = w1 * h1
                if area_c > 0 and area_inter / area_c > 0.6:
                    duplicado = True
                    break
        if not duplicado:
            unicos.append(c)

    unicos.sort(key=lambda r: r[2] * r[3], reverse=True)
    return unicos[:5]


def preprocessar_ocr(crop):
    """Prepara o crop para Tesseract com várias binarizações."""
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    else:
        gray = crop

    h, w = gray.shape
    # Upscale se pequeno
    if w < 160:
        scale = 200 / max(w, 1)
        gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    resultados = []

    # ── Pipeline normal ──
    clahe = cv2.createCLAHE(clipLimit=3.5, tileGridSize=(8, 8))
    eq = clahe.apply(gray)
    _, bin1 = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    bin2 = cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                  cv2.THRESH_BINARY, 11, 2)
    bin3 = cv2.adaptiveThreshold(eq, 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                  cv2.THRESH_BINARY, 11, 2)
    _, bin4 = cv2.threshold(eq, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    for img, nome in [(bin1, 'otsu'), (bin2, 'adapt_g'), (bin3, 'adapt_m'), (bin4, 'otsu_inv')]:
        resultados.append((cv2.medianBlur(img, 3), nome))

    return resultados


def preprocessar_ocr_agressivo(crop):
    """Pipeline mais agressiva para matrículas desgastadas."""
    if len(crop.shape) == 3:
        gray = cv2.cvtColor(crop, cv2.COLOR_RGB2GRAY)
    else:
        gray = crop

    resultados = []
    h, w = gray.shape
    scale = max(2, 400 // max(w, 1))
    big = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)

    clahe = cv2.createCLAHE(clipLimit=2.0, tileGridSize=(8, 8))
    eq = clahe.apply(big)
    blur = cv2.GaussianBlur(eq, (3, 3), 0)

    _, otsu = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    resultados.append((otsu, 'otsu_hr'))

    _, inv = cv2.threshold(blur, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    resultados.append((inv, 'otsu_inv_hr'))

    kernel = np.array([[-0.5, -0.5, -0.5], [-0.5, 5.0, -0.5], [-0.5, -0.5, -0.5]])
    sharp = cv2.filter2D(blur, -1, kernel)
    _, sharp_otsu = cv2.threshold(sharp, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    resultados.append((sharp_otsu, 'sharp_hr'))

    big_gray = cv2.resize(gray, None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
    adapt = cv2.adaptiveThreshold(big_gray, 255, cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
                                    cv2.THRESH_BINARY, 11, 2)
    resultados.append((adapt, 'adapt_hr'))

    return resultados


# ─── Singletons OCR ───
_easyocr = None
_paddleocr = None

def get_easyocr():
    global _easyocr
    if _easyocr is None:
        import easyocr
        _easyocr = easyocr.Reader(['pt'], gpu=False, verbose=False)
    return _easyocr

def get_paddleocr():
    global _paddleocr
    if _paddleocr is None:
        from paddleocr import PaddleOCR
        _paddleocr = PaddleOCR(use_angle_cls=False, lang='en', show_log=False)
    return _paddleocr


def ler_texto_paddleocr(crop_rgb):
    """OCR com PaddleOCR — específico para matrículas, confiança alta."""
    import paddleocr
    ocr = get_paddleocr()
    try:
        # Upscale para ~400px (ajuda em crops pequenos)
        h, w = crop_rgb.shape[:2]
        if h < 80 or w < 200:
            scale = max(200 / max(w, 1), 80 / max(h, 1))
            if scale > 1.2:
                crop_rgb = cv2.resize(crop_rgb, None, fx=scale, fy=scale,
                                       interpolation=cv2.INTER_CUBIC)

        # Guardar temporariamente para PaddleOCR (precisa de path)
        tmp_path = '/tmp/_plate_paddle.jpg'
        cv2.imwrite(tmp_path, cv2.cvtColor(crop_rgb, cv2.COLOR_RGB2BGR))

        # PaddleOCR faz det+rec integrados; usar det=False para só reconhecimento
        # mas primeiro testar com det (lê texto de toda a imagem)
        result = ocr.ocr(tmp_path, det=False, cls=False)
        if result:
            textos = []
            for line in result:
                if isinstance(line, tuple) and len(line) == 2:
                    text, conf = line
                    if conf and conf > 0.3:
                        textos.append(text.upper().strip())
                elif isinstance(line, list):
                    for item in line:
                        if isinstance(item, list) and len(item) >= 2:
                            text, conf = item[-1], item[-2] if isinstance(item[-1], float) else (item[1], item[0])
                            if isinstance(text, str) and isinstance(conf, (int, float)) and conf > 0.3:
                                textos.append(text.upper().strip())
            if textos:
                full = ''.join(re.sub(r'[^A-Z0-9]', '', t) for t in textos)
                if len(full) >= 4:
                    return full

        # Fallback: tentar com det (deteção automática)
        result = ocr.ocr(tmp_path)
        if result and result[0]:
            textos = []
            for item in result[0]:
                if isinstance(item, list) and len(item) == 2:
                    bbox, (text, conf) = item
                    if conf > 0.3:
                        textos.append(text.upper().strip())
            if textos:
                textos.sort(key=lambda t: -len(t))  # preferir o mais longo
                full = ''.join(re.sub(r'[^A-Z0-9]', '', t) for t in textos)
                if len(full) >= 4:
                    return full
    except:
        pass
    return ""


def ler_texto_easyocr(crop_rgb):
    """Fallback OCR com EasyOCR."""
    reader = get_easyocr()
    try:
        h, w = crop_rgb.shape[:2]
        target_w = 600
        if w < target_w:
            scale = target_w / max(w, 1)
            crop_rgb = cv2.resize(crop_rgb, None, fx=scale, fy=scale,
                                   interpolation=cv2.INTER_CUBIC)

        for width_ths in [0.3, 0.7]:
            for allowlist in ['ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', None]:
                kw = dict(detail=1, paragraph=False, width_ths=width_ths)
                if allowlist:
                    kw['allowlist'] = allowlist
                results = reader.readtext(crop_rgb, **kw)
                results_sorted = sorted(results, key=lambda r: r[0][0][0])
                texto = ''.join(re.sub(r'[^A-Z0-9]', '', t.upper()) for _, t, _ in results_sorted)
                if texto and len(texto) >= 4:
                    return texto
    except:
        pass
    return ""


def ler_texto_tesseract(processed_images):
    """Último fallback OCR com Tesseract."""
    configs = [
        ('--psm 7 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', 7),
        ('--psm 8 -c tessedit_char_whitelist=ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789', 8),
        ('--psm 7', 7),
    ]

    melhores = []
    for proc_img, met_name in processed_images:
        for config_str, psm in configs:
            try:
                texto = pytesseract.image_to_string(proc_img, lang='por+eng',
                                                     config=config_str)
                texto = re.sub(r'[^A-Z0-9]', '', texto).strip()
                if len(texto) >= 4:
                    score = len(texto)
                    if re.search(r'[A-Z]', texto) and re.search(r'\d', texto):
                        score += 10
                    if len(set(texto)) < len(texto) * 0.5:
                        score -= 5
                    melhores.append((score, texto, met_name, psm))
            except:
                pass

    if not melhores:
        return ""

    melhores.sort(key=lambda x: x[0], reverse=True)
    return melhores[0][1]


def ler_texto(crop_rgb, processed_images):
    """Pipeline OCR: PaddleOCR (primário) → EasyOCR → Tesseract."""
    texto = ler_texto_paddleocr(crop_rgb)
    if texto:
        return texto
    texto = ler_texto_easyocr(crop_rgb)
    if texto:
        return texto
    return ler_texto_tesseract(processed_images)


# ─── Mapa de caracteres ambíguos ───
# (caractere_lido -> possível_correção)
_CHARS_AMBIGUOS = {
    '0': 'O', '1': 'L', '2': 'Z', '4': 'A', '5': 'S', '6': 'G', '8': 'B',
    'I': '1', 'L': '1', 'O': '0', 'S': '5', 'Z': '2', 'B': '8', 'G': '6',
    'Q': '0',  # Q lido como 0
}

# Pares que costumam ser confundidos pelo OCR
# (caractere_errado -> correção_provável para cada contexto)
_CONFUSOES_OCR = [
    ('I', '1'), ('1', 'I'),
    ('Z', '2'), ('2', 'Z'),
    ('O', '0'), ('0', 'O'),
    ('S', '5'), ('5', 'S'),
    ('B', '8'), ('8', 'B'),
    ('G', '6'), ('6', 'G'),
    ('L', '1'), ('1', 'L'),
    ('I', '3'), ('3', 'I'),  # I e 3 confundem-se em matrículas desgastadas
    ('E', '3'), ('3', 'E'),
    ('F', '1'),
]


def _corrigir_grupo(grupo, tipo_esperado):
    """
    Corrige caracteres ambíguos num grupo de 2 caracteres.
    tipo_esperado: 'letras' ou 'numeros'
    
    Para grupos mistos (ex: '2I'), tenta várias combinações
    e retorna a primeira que resulta num grupo homogéneo.
    """
    if len(grupo) != 2:
        return grupo

    if _grupo_homogeneo(grupo):
        return grupo

    # Corrigir caractere ambíguo para numérico
    def _num(ch):
        mapa = {'I':'3','1':'3','Z':'2','2':'2','O':'0','0':'0',
                'S':'5','5':'3','8':'8','G':'6','6':'6',
                'L':'1','E':'3','3':'3','T':'1','l':'3','e':'3',
                'F':'3','f':'3'}
        return mapa.get(ch, ch)

    # Corrigir caractere ambíguo para letra
    def _let(ch):
        mapa = {'1':'L','I':'I','0':'O','O':'O','2':'Z','Z':'Z',
                '5':'S','S':'S','8':'B','B':'B','6':'G','G':'G',
                '3':'E','E':'E','L':'L','l':'L','e':'E'}
        return mapa.get(ch, ch)

    if tipo_esperado == 'numeros':
        c1, c2 = grupo[0], grupo[1]
        # Caracteres que são inequivocamente NÚMERO
        DIGITOS_SEGUROS = set('0123456789')
        if c1 in DIGITOS_SEGUROS and not c2.isdigit():
            # Só o segundo é ambíguo -> corrigir
            return c1 + _num(c2)
        if not c1.isdigit() and c2 in DIGITOS_SEGUROS:
            return _num(c1) + c2
        # Ambos ambíguos -> corrigir ambos
        return _num(c1) + _num(c2)
    else:
        c1, c2 = grupo[0], grupo[1]
        LETRAS_SEGURAS = set('ABCDEFGHJKLMNOPQRSTUVWXYZ')
        if c1 in LETRAS_SEGURAS and c2.upper() not in LETRAS_SEGURAS:
            return c1 + _let(c2)
        if c1.upper() not in LETRAS_SEGURAS and c2 in LETRAS_SEGURAS:
            return _let(c1) + c2
        return _let(c1) + _let(c2)


def _grupo_homogeneo(grupo):
    """Verifica se grupo é só letras ou só números."""
    if len(grupo) != 2:
        return False
    return grupo.isalpha() or grupo.isdigit()


# Códigos de distrito para galeras (reboques) — Portugal
# Códigos de distrito para galeras (reboques) — Portugal
_DISTRITOS_GALERAS = [
    'A', 'AN', 'AV', 'BE', 'BN', 'BR', 'C', 'CB', 'E', 'FA', 'G',
    'H', 'L', 'LE', 'M', 'P', 'SA', 'SE', 'VC', 'VI', 'VR'
]

# Nome dos distritos (para exibição)
_DISTRITOS_NOMES = {
    'A': 'Ponta Delgada (Açores)',
    'AN': 'Angra do Heroísmo (Açores)',
    'AV': 'Aveiro',
    'BE': 'Beja',
    'BN': 'Bragança',
    'BR': 'Braga',
    'C': 'Coimbra',
    'CB': 'Castelo Branco',
    'E': 'Évora',
    'FA': 'Faro',
    'G': 'Guarda',
    'H': 'Horta (Açores)',
    'L': 'Lisboa',
    'LE': 'Leiria',
    'M': 'Funchal (Madeira)',
    'P': 'Porto',
    'SA': 'Santarém',
    'SE': 'Setúbal',
    'VC': 'Viana do Castelo',
    'VI': 'Viseu',
    'VR': 'Vila Real',
}


def _formato_galeras(texto):
    """
    Tenta encaixar como matrícula de galera (reboque).
    Formato: AA-NNNNNN (1-2 letras + 1-6 números)
    """
    texto = texto.upper().replace('-', '').replace(' ', '')
    texto = re.sub(r'[^A-Z0-9]', '', texto)

    if len(texto) < 2:
        return None

    # Remover caracteres de ruído no INÍCIO (letras não ambíguas que não são distrito)
    # e no FIM (letras que não fazem parte da matrícula)
    chars_ambig_numeros = set('OIZSGBL')
    while len(texto) > 2:
        first = texto[0]
        if first.isalpha() and first not in [d[0] for d in _DISTRITOS_GALERAS]:
            texto = texto[1:]
        else:
            break
    # Remover letras não ambíguas no fim (ruído tipo 'C', 'X', etc)
    while len(texto) > 2:
        last = texto[-1]
        if last.isalpha() and last.upper() not in chars_ambig_numeros:
            texto = texto[:-1]
        else:
            break

    # Galeras têm formato LETRAS + NÚMEROS (tudo letras primeiro, depois números)
    # Se houver letras depois de números, não é galera
    primeiro_num = -1
    for idx, ch in enumerate(texto):
        if ch.isdigit():
            primeiro_num = idx
            break
    if primeiro_num == -1:
        return None  # só letras, não é galera
    # Verificar se há letras DEPOIS do primeiro número
    # As galeras têm formato LETRAS + NUMEROS (sem letras na parte numerica)
    # Permitir algumas letras ambíguas (O->0, I->1, etc) mas só se forem minoria
    letras_depois = [ch for ch in texto[primeiro_num:] if ch.isalpha()]
    nums_depois = [ch for ch in texto[primeiro_num:] if ch.isdigit()]
    if letras_depois:
        # Se mais letras que números na parte numérica, não é galera
        if len(letras_depois) > len(nums_depois):
            return None
        chars_ambig_numeros = set('OIZSGBL')
        if not all(ch.upper() in chars_ambig_numeros for ch in letras_depois):
            return None

    # Se tem 2 letras no início e a 2ª é uma letra CLARAMENTE letra (não ambígua
    # para números), provavelmente é formato carro AA-00-AA.
    # Verificar: se a 2ª letra for letra segura que NÃO é ambígua como número
    letras_seguras_nao_ambig = set('CDFHJKMNPRTUVWXYZ')
    if len(texto) >= 2:
        if texto[0].isalpha() and len(texto) > 1 and texto[1].isalpha():
            segunda = texto[1].upper()
            # Se segunda letra não é ambígua para números (como J, H) e
            # o distrito de 2 letras não existe na lista
            if segunda in letras_seguras_nao_ambig:
                distrito_2l = texto[:2].upper()
                if distrito_2l not in _DISTRITOS_GALERAS:
                    # Pode ainda ser galera tipo AR (A + letra nao-distrito)? Não.
                    return None

    # Procurar ponto de separação entre letras e números
    # Galeras: 1-2 letras (distrito) + 1-6 números
    # Tentar primeiro 2 letras (evita A ser escolhido em vez de AV)
    resultados = []
    for i in range(min(3, len(texto)), 0, -1):  # 2, depois 1
        letras = texto[:i]
        nums = texto[i:]

        # Corrigir ambiguidades nas letras
        letras_corrigidas = ''
        for ch in letras:
            if ch.isalpha():
                letras_corrigidas += ch
            elif ch == '1':
                letras_corrigidas += 'L'
            elif ch == '0':
                letras_corrigidas += 'O'
            elif ch == '5':
                letras_corrigidas += 'S'
            elif ch == '8':
                letras_corrigidas += 'B'
            else:
                letras_corrigidas += ch

        # Corrigir ambiguidades nos números
        nums_corrigidos = ''
        num_map = str.maketrans('OIZSGBL', '0125681')
        for ch in nums:
            if ch.isdigit():
                nums_corrigidos += ch
            else:
                nums_corrigidos += ch.translate(num_map)

        nums_limpos = re.sub(r'[^0-9]', '', nums_corrigidos)
        letras_limpas = re.sub(r'[^A-Z]', '', letras_corrigidas)

        if not letras_limpas or not nums_limpos:
            continue

        if len(nums_limpos) < 1 or len(nums_limpos) > 6:
            continue

        # Verificar se o código de distrito é válido
        distrito_valido = False
        for distrito in _DISTRITOS_GALERAS:
            if letras_limpas == distrito:
                distrito_valido = True
                break

        if not distrito_valido:
            continue

        # Pontuar: preferir match exato (sem correções) e 2 letras
        bonus = 0
        if letras_limpas == letras:
            bonus += 2
        if i == 2:
            bonus += 1  # preferir 2 letras (mais específico)
        resultados.append((bonus, f"{letras_limpas}-{nums_limpos}"))

    # Só aceitar se a parte numérica for maioritariamente números
    # (após correção de ambiguidades, >= 80% devem ser dígitos)
    resultados_filtrados = []
    for bonus, fmt in resultados:
        partes = fmt.split('-')
        if len(partes) == 2:
            nums = partes[1]
            dig_count = sum(1 for c in nums if c.isdigit())
            # Pelo menos tantos dígitos na parte numérica como no formato carro normal
            if dig_count >= max(len(nums) - 1, 1):
                resultados_filtrados.append((bonus, fmt))

    if resultados_filtrados:
        resultados_filtrados.sort(key=lambda x: x[0], reverse=True)
        return resultados_filtrados[0][1]

    return None


def _melhor_formato_pt(texto):
    """
    Tenta encaixar o texto lido num dos formatos PT válidos.
    Usa grupos homogéneos e corrige caracteres ambíguos.
    Primeiro tenta formato padrão (carro/mota), depois galeras (reboque).
    """
    original = texto
    texto = texto.upper().replace('-', '').replace(' ', '')

    # Remover caracteres extra (especialmente no início/fim)
    texto = re.sub(r'[^A-Z0-9]', '', texto)

    # ── Tentar formato de galeras primeiro ──
    galera = _formato_galeras(original)
    if galera:
        return galera

    if len(texto) < 5:
        return texto

    # Se tem 7+ chars, remover extremos que são ruído
    if len(texto) >= 7:
        # Tentar encontrar 6 chars válidos dentro
        matches = []
        for start in range(len(texto) - 5):
            cand = texto[start:start+6]
            result = _tentar_formatos(cand)
            if result:
                # Pontuar: preferir slices perto do início (menos ruído à esquerda)
                qtd_letras = sum(1 for c in cand if c.isalpha())
                qtd_nums = sum(1 for c in cand if c.isdigit())
                # Bónus se tiver mix letras+números equilibrado
                score = -start * 2  # penalizar slices que cortam início
                if 2 <= qtd_letras <= 4 and 2 <= qtd_nums <= 4:
                    score += 3
                # Bónus extra se o slice começa no início
                if start == 0:
                    score += 5
                matches.append((score, result))
        if matches:
            matches.sort(key=lambda x: x[0], reverse=True)
            return matches[0][1]
        # Se não achou, truncar
        if len(texto) > 6:
            meio = len(texto) // 2
            texto = texto[meio-3:meio+3] if meio >= 3 else texto[:6]

    if len(texto) > 6:
        texto = texto[:6]
    if len(texto) < 5:
        return texto

    return _tentar_formatos(texto) or texto


def _gerar_variantes_grupo(grupo, tipo_esperado):
    """Gera todas as variantes possíveis para um grupo ambíguo.
    
    Retorna lista de (texto_corrigido, peso, tag_explicativa)
    peso: 2=match perfeito, 1=corrigido, 0=chute
    """
    if _grupo_homogeneo(grupo):
        return [(grupo, 3, 'perfeito')]

    variantes = set()
    variantes.add((grupo, 1, 'original'))  # sempre manter original

    # Tentar correção para o tipo esperado
    corr = _corrigir_grupo(grupo, tipo_esperado)
    if corr != grupo and _grupo_homogeneo(corr):
        variantes.add((corr, 2, 'corrigido'))

    # Para grupos completamente misturados, tentar mutações caractere a caractere
    # Ex: '2I' -> pode ser '21' (nums) ou 'ZI' (letras)
    for idx, ch in enumerate(grupo):
        if ch in _CHARS_AMBIGUOS or ch in {v for vals in [_CHARS_AMBIGUOS.values()] for v in vals}:
            # Tentar interpretar como letra
            as_letra = list(grupo)
            as_letra[idx] = _CHARS_AMBIGUOS.get(ch, ch)
            as_letra_str = ''.join(as_letra)
            corr_letra = _corrigir_grupo(as_letra_str, 'letras')
            if _grupo_homogeneo(corr_letra):
                variantes.add((corr_letra, 2, 'letras'))

            # Tentar interpretar como número
            as_num = list(grupo)
            num_map = str.maketrans('IOZLSGB', '1025868')
            as_num[idx] = ch.translate(num_map)
            as_num_str = ''.join(as_num)
            corr_num = _corrigir_grupo(as_num_str, 'numeros')
            if _grupo_homogeneo(corr_num):
                variantes.add((corr_num, 2, 'numeros'))

    # Se tem um digito claro, priorizar interpretação númerica para esse grupo
    # Se tem letra clara, priorizar letras
    if any(c.isdigit() for c in grupo):
        corr_force = _corrigir_grupo(grupo, 'numeros')
        if _grupo_homogeneo(corr_force):
            variantes.add((corr_force, 2, 'forcado_num'))
    if any(c.isalpha() for c in grupo):
        corr_force = _corrigir_grupo(grupo, 'letras')
        if _grupo_homogeneo(corr_force):
            variantes.add((corr_force, 2, 'forcado_letra'))

    # Dar peso extra quando a variante corresponde ao tipo esperado
    # (um grupo misto com pelo menos uma letra quase nunca é número)
    result = []
    for g, p, tag in variantes:
        bonus = 0
        if tipo_esperado == 'letras' and g.isalpha():
            bonus = 2
        elif tipo_esperado == 'numeros' and g.isdigit():
            bonus = 2
        # Se o grupo original tem letras E digitos, penalizar a conversão p/ numeros
        if any(c.isalpha() for c in grupo) and any(c.isdigit() for c in grupo):
            if g.isdigit():
                bonus -= 1
        result.append((g, p + bonus, tag))
    return result


def _tentar_formatos(texto):
    """Tenta todos os formatos PT com correção de ambiguidades."""
    if len(texto) not in (5, 6):
        return None

    if len(texto) == 5:
        texto = texto[:2] + '0' + texto[2:]

    # Todos os formatos PT possíveis
    formatos_pt = [
        ('letras', 'numeros', 'numeros'),
        ('numeros', 'numeros', 'letras'),
        ('numeros', 'letras', 'numeros'),
        ('letras', 'numeros', 'letras'),
    ]

    g1, g2, g3 = texto[:2], texto[2:4], texto[4:]
    melhores = []

    for tipos in formatos_pt:
        v1 = _gerar_variantes_grupo(g1, tipos[0])
        v2 = _gerar_variantes_grupo(g2, tipos[1])
        v3 = _gerar_variantes_grupo(g3, tipos[2])

        from itertools import product
        for combo in product(v1, v2, v3):
            grupos_final = [c[0] for c in combo]
            pesos = [c[1] for c in combo]
            # Verificar se cada grupo corresponde ao tipo esperado
            valido = True
            for gf, tp in zip(grupos_final, tipos):
                if tp == 'letras' and not gf.isalpha():
                    valido = False
                    break
                if tp == 'numeros' and not gf.isdigit():
                    valido = False
                    break
            if valido:
                peso_total = sum(pesos)
                # Bónus se o grupo for homogéneo naturalmente (não precisou de correção)
                grupos_orig = [g1, g2, g3]
                for go, gf in zip(grupos_orig, grupos_final):
                    if go == gf:
                        peso_total += 1
                resultado = f"{grupos_final[0]}-{grupos_final[1]}-{grupos_final[2]}"
                melhores.append((peso_total, resultado))

    if melhores:
        melhores.sort(key=lambda x: x[0], reverse=True)
        return melhores[0][1]

    return None


def formatar_matricula(raw):
    """Tenta formatar como matrícula PT."""
    if not raw:
        return ""
    return _melhor_formato_pt(raw) or raw


def formatar_matricula_label(raw):
    """Formata e identifica se é veículo ligeiro ou galera."""
    if not raw:
        return "", ""
    texto = raw.upper().replace('-', '').replace(' ', '')
    texto = re.sub(r'[^A-Z0-9]', '', texto)
    result = _formato_galeras(texto)
    if result:
        return result, 'galera'
    result = _melhor_formato_pt(texto)
    if result and '-' in result:
        return result, 'veiculo'
    return result or raw, ''


def processar_imagem(img_path, guardar_output=True):
    """Pipeline completa: veículo → matrícula → OCR."""
    img = cv2.imread(img_path)
    if img is None:
        print(f"❌ Não foi possível ler: {img_path}")
        return []

    img_rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    h_orig, w_orig = img.shape[:2]

    print(f"📄 A analisar: {img_path} ({w_orig}x{h_orig})")
    print("=" * 65)
    print("🔍  LEITOR DE MATRÍCULAS v2 — Pipeline 2 Passos")
    print("=" * 65)

    # ── Pipeline 2 passos ──
    deteccoes = pipeline_2passos(img_rgb)

    if not deteccoes:
        print("\n❌ Nenhuma matrícula detetada.")
        print("💡 Dicas: imagem frontal, bem iluminada, sem reflexos.\n")
        return []

    if guardar_output:
        os.makedirs("output", exist_ok=True)

    img_display = img.copy()
    resultados = []

    for i, det in enumerate(deteccoes[:5]):
        crop = det['crop']
        bbox = det['bbox']
        x, y, w, h = bbox

        # OCR: normal + agressivo se falhar
        procs = preprocessar_ocr(crop)
        texto = ler_texto(crop, procs)
        if not texto:
            procs_agg = preprocessar_ocr_agressivo(crop)
            texto = ler_texto(crop, procs_agg)
            if texto:
                procs = procs_agg
            else:
                procs = procs + procs_agg

        texto_fmt, tipo_label = formatar_matricula_label(texto)

        if guardar_output:
            crop_bgr = cv2.cvtColor(crop, cv2.COLOR_RGB2BGR)
            cv2.imwrite(f"output/deteccao_{i+1}.jpg", crop_bgr)
            for j, (proc_img, nome) in enumerate(procs[:2]):
                cv2.imwrite(f"output/deteccao_{i+1}_{nome}.jpg", proc_img)

        det_label = f"YOLO({det['confianca']:.2f})" if det['metodo'] == 'yolo_2passos' else det['metodo']
        veic_label = f" [{det['veiculo']} {det['veiculo_conf']:.2f}]" if det['veiculo'] != 'fullframe' else ""

        print(f"\n📸 Deteção #{i+1} | {det_label}{veic_label} | {w}x{h}px")
        print(f"   📖 OCR: \033[1;33m{texto if texto else '(vazio)'}\033[0m")
        if texto_fmt and texto_fmt != texto and '-' in texto_fmt:
            tipo_emoji = '🛞' if tipo_label == 'galera' else '🚗'
            print(f"   ✅ Matrícula: \033[1;32m{texto_fmt}\033[0m {tipo_emoji}")

        # Desenhar na imagem
        cor = (0, 255, 0) if texto else (0, 165, 255)
        cv2.rectangle(img_display, (x, y), (x + w, y + h), cor, 2)
        label = texto_fmt if texto_fmt else f"det{i+1}"
        cv2.putText(img_display, label, (x, y - 5),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.5, cor, 1)

        resultados.append({
            'metodo': det['metodo'],
            'confianca': det['confianca'],
            'veiculo': det['veiculo'],
            'veiculo_conf': det['veiculo_conf'],
            'bbox': bbox,
            'texto_cru': texto,
            'texto_formatado': texto_fmt,
        })

    if guardar_output:
        cv2.imwrite("output/resultado.jpg", img_display)

    print(f"\n📁 Imagens guardadas em output/")
    print("=" * 65)
    return resultados


def modo_cam():
    """Modo câmara em tempo real."""
    print("📷 Modo câmara — ESC para sair, ESPAÇO para capturar\n")
    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("❌ Não foi possível abrir a câmara.")
        return

    coco = get_coco()
    plate_model = get_plate()

    print("🔴 Câmara ativa. Prima ESPAÇO para capturar, ESC para sair.")
    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Pipeline 2 passos ao vivo
        veiculos = []
        results = coco(frame, conf=0.3, verbose=False)
        for r in results:
            boxes = r.boxes
            if boxes is None:
                continue
            for b in boxes:
                cls = int(b.cls[0])
                if cls not in VEICULOS_COCO:
                    continue
                x1, y1, x2, y2 = map(int, b.xyxy[0])
                veiculos.append((cls, (x1, y1, x2, y2)))

        for cls_id, (vx1, vy1, vx2, vy2) in veiculos:
            # Moldura do veículo
            cv2.rectangle(frame, (vx1, vy1), (vx2, vy2), (255, 0, 0), 1)
            cv2.putText(frame, VEICULOS_COCO[cls_id], (vx1, vy1 - 5),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.4, (255, 0, 0), 1)

            if plate_model:
                veh_crop = frame[vy1:vy2, vx1:vx2]
                results = plate_model(veh_crop, conf=0.2, verbose=False)
                for r in results:
                    boxes = r.boxes
                    if boxes is None:
                        continue
                    for b in boxes:
                        px1, py1, px2, py2 = map(int, b.xyxy[0])
                        conf = float(b.conf[0])
                        ox1, oy1 = vx1 + px1, vy1 + py1
                        cv2.rectangle(frame, (ox1, oy1), (vx1 + px2, vy1 + py2),
                                      (0, 255, 0), 2)
                        cv2.putText(frame, f"Mat {conf:.2f}", (ox1, oy1 - 5),
                                    cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 255, 0), 1)

        cv2.imshow("Leitor de Matriculas v2 - ESC sair, ESPACO capturar", frame)
        key = cv2.waitKey(1) & 0xFF

        if key == 27:
            break
        elif key == 32:
            timestamp = int(cv2.getTickCount())
            path = f"output/captura_{timestamp}.jpg"
            cv2.imwrite(path, frame)
            print(f"\n📸 Captura guardada: {path}")
            processar_imagem(path)

    cap.release()
    cv2.destroyAllWindows()
    print("👋 Câmara fechada.")


def main():
    parser = argparse.ArgumentParser(description="Leitor de Matrículas v2")
    parser.add_argument("imagem", nargs="?", help="Caminho da imagem")
    parser.add_argument("--cam", action="store_true", help="Modo câmara")
    args = parser.parse_args()

    if args.cam:
        modo_cam()
    elif args.imagem:
        processar_imagem(args.imagem)
    else:
        print("📸 A gerar imagem de teste...")
        criar_imagem_teste()
        img_path = "teste_matricula.png"
        print(f"   → {img_path}\n")
        processar_imagem(img_path)


def criar_imagem_teste():
    """Cria imagem de teste com matrícula sintética."""
    from PIL import Image, ImageDraw, ImageFont
    w, h = 520, 120
    img = Image.new('RGB', (w, h), (255, 230, 0))
    draw = ImageDraw.Draw(img)
    draw.rectangle([2, 2, w - 3, h - 3], outline=(0, 0, 0), width=3)
    draw.rectangle([5, 5, 50, h - 5], fill=(0, 51, 153))
    try:
        f_peq = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 28)
        f_gde = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVuSans-Bold.ttf", 52)
    except:
        f_peq = f_gde = ImageFont.load_default()
    draw.text((16, 38), "P", fill=(255, 255, 255), font=f_peq)
    texto = "AB-12-34"
    bx = draw.textbbox((0, 0), texto, font=f_gde)
    tw, th = bx[2] - bx[0], bx[3] - bx[1]
    draw.text((60 + (w - 60 - tw) // 2, (h - th) // 2), texto, fill=(0, 0, 0), font=f_gde)
    img.save("teste_matricula.png")


if __name__ == "__main__":
    main()
