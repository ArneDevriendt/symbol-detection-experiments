# 02 - Code-uitleg en verbanden

## 1. Het gemeenschappelijke contract
Elke detector is een functie:
```
detect(image_bgr, args) -> [ {"label": "Silo", "score": 0.91, "box": (x, y, breedte, hoogte)}, ... ]
```
`box` is altijd links-boven + breedte/hoogte in pixels. Omdat alle methodes dit volgen, kan de rest (tekenen, opslaan,
scoren) voor alle methodes identiek zijn. Dat is de basis van een eerlijke vergelijking.

## 2. Stroom van één run
```
python exp1_baseline/template_matching.py schema.png --experiment naam
        |
        v
common/runner.py: run_detector()
   |- leest argumenten (build_parser)               --experiment, --symbols, --truth, --out-dir, --csv ...
   |- leest de afbeelding
   |- detect(image, args)  <-- de methode zelf (tijd wordt gemeten)
   |- save_and_score():
   |     |- results/<experiment>__<schema>.png   (common/drawing.py: kader + kleur per label)
   |     |- results/<experiment>__<schema>.txt   (common/boxes_io.py: label x y w h score)
   |     '- bestaat data/ground_truth/<schema>.txt?  -> common/evaluation.py -> tabel + results/results.csv
```

## 3. Bestand per bestand

### `common/`
| Bestand | Inhoud |
|---|---|
| `geometry.py` | `overlap_area`, `intersection_over_union`, `non_maximum_suppression`, `remove_contained` |
| `boxes_io.py` | `read_boxes` / `write_boxes` voor het txt-formaat `label x y w h [score]` |
| `drawing.py` | `color_for_label` (vaste kleur via CRC32 van de labeltekst), `draw_detections` |
| `evaluation.py` | `evaluate` (TP/FP/FN, precision, recall, F1 per label + `ALL`), `append_to_csv`; ook als command line (`python -m common.evaluation`) |
| `runner.py` | `run_detector`, `build_parser`, `load_symbol_templates`, `save_and_score`, `default_truth_path` |

### `exp1_baseline/`
| Bestand | Inhoud |
|---|---|
| `template_matching.py` | `cv2.matchTemplate` (TM_CCOEFF_NORMED) op grijswaarden, schaal 1.0, drempel; **geen nabewerking** |
| `feature_matching.py` | SIFT + BFMatcher (k=2) + Lowe ratio + `findHomography` (RANSAC); max één box per symbool |
| `yolo_train.py` | trainen met `--device cpu` of `0`; schrijft tijd + val-mAP naar `results/yolo_training.csv` |
| `yolo_detect.py` | laadt `runs/<naam>/weights/best.pt`, `model.predict(...)`, geeft kaders in het gemeenschappelijke formaat |

### `exp2_template_improvements/`
| Bestand | Inhoud |
|---|---|
| `template_matching_steps.py` | Dezelfde matching als baseline, maar met zes schakelaars (`STEP_NAMES`). `detect_with_steps(image, templates, enabled)` is de kernfunctie. |
| `run_ablation.py` | Voert stap 0..6 cumulatief uit op alle opgegeven schema's, scoort ze, schrijft CSV + samenvattingstabel |

Hoe de stappen in de code zitten (`find_candidates`):
1. `multi_scale`: `MANY_SCALES` i.p.v. `[1.0]`.
2. `preprocess`: `preprocess()` (255-gray, Gaussian blur) op schema én template.
3. `remove_contained` en 4. `nms` worden na het verzamelen van alle kandidaten toegepast (eerst fragmenten, dan overlap).
5. `label_thresholds`: `LABEL_THRESHOLDS.get(label, THRESHOLD)`.
6. `erase_rounds`: de lus in `detect_with_steps` (schilder gevonden boxen wit en zoek opnieuw).

Opmerking: de volgorde in `STEP_NAMES` is de volgorde van *toevoegen*; in de code wordt `remove_contained` altijd vóór
`nms` toegepast (anders kan NMS een echt symbool wegdrukken met een fragment, zie het oude logboek).

### `exp3_feature_matching_rich_symbols/feature_matching.py`
- `--mode single`: gelijk aan exp. 1 (functie `match_single`).
- `--mode multi` (`match_multi`): per symbool tot `MAX_INSTANCES` keer:
  1. `knnMatch` met `CANDIDATES=4` kandidaten per symbool-keypoint, enkel op de nog beschikbare scheme-keypoints;
  2. behoud kandidaten tot `DISTANCE_TOLERANCE` (30%) slechter dan de beste (i.p.v. Lowe);
  3. `estimateAffinePartial2D` + RANSAC (schaal, rotatie, translatie);
  4. verwijder de gebruikte keypoints; herhaal;
  5. controleer plausibele schaal (`SCALE_RANGE`), projecteer de omtrek -> box.
- Daarna `non_maximum_suppression`.
- Standaard-symbolenmap voor dit script: `data/symbols_set2_rich` (overschrijfbaar met `--symbols`).

### `tools/`
| Bestand | Doel |
|---|---|
| `annotate.py` | Grondwaarheid tekenen (A = toevoegen met 2 hoekpunten + label, klik = selecteren, D = verwijderen, S = opslaan). Laadt een bestaand bestand of een concept (`--load`). |
| `txt_to_yolo.py` | pixel-txt -> YOLO-labelbestand (genormaliseerd, `klasse xc yc w h`) |
| `prepare_yolo_dataset.py` | map met afbeeldingen + YOLO-labels -> `data/yolo_dataset/` met **seed-gebonden** train/val-split en `data.yaml` |

## 4. Bestandsformaten
- **Detecties/grondwaarheid:** `label<TAB>x<TAB>y<TAB>w<TAB>h[<TAB>score]`. Regels met `#` worden genegeerd. Labels zonder spaties.
- **`results/results.csv`:** `experiment, schema, label, tp, fp, fn, precision, recall, f1, seconds` (één rij per label + `ALL`). Importeer in Excel voor grafieken.
- **`results/yolo_training.csv`:** `name, device, model, epochs, imgsz, batch, seed, train_seconds, val_map50, val_map50_95`.

## 5. Naamafspraken
Beschrijvende variabelenamen (`match_scores`, `template_gray`, `scheme_keypoints`); korte namen alleen voor coördinaten (`x`, `y`).
Experimentnamen: `exp<nummer>_<techniek>[_<variant>]`, bv. `exp1_yolo_gpu`, `exp2_step3_nms`, `exp3_feature_multi`.
