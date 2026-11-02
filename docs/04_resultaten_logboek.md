# 04 - Resultaten en logboek (in te vullen)

Kopieer het sjabloon per run. Cijfers komen uit `results/results.csv` (label `ALL`).

## Run-sjabloon
| Veld | Waarde |
|---|---|
| Datum | |
| Commit (`git rev-parse --short HEAD`) | |
| Experiment-naam (`--experiment`) | |
| Schema | |
| Symbolenset | |
| Parameters (drempel, schalen, conf, imgsz, epochs, ...) | |
| TP / FP / FN | |
| Precision / Recall / F1 | |
| Tijd (s) | |
| Observaties (welke symbolen fout? waarom?) | |

## Overzichtstabel experiment 1 (invullen)
| Methode | Schema | TP | FP | FN | Precision | Recall | F1 | Tijd (s) |
|---|---|---|---|---|---|---|---|---|
| Template (baseline) | schema1 | | | | | | | |
| Feature (baseline) | schema1 | | | | | | | |
| YOLOv8 CPU-getraind | schema1 | | | | | | | |
| YOLOv8 GPU-getraind | schema1 | | | | | | | |
| (idem voor schema2, schema3) | | | | | | | | |

### YOLO training (uit `results/yolo_training.csv`)
| Run | Device | Epochs | imgsz | Trainingstijd | val mAP50 | val mAP50-95 |
|---|---|---|---|---|---|---|
| yolo_cpu | cpu | | | | | |
| yolo_gpu | 0 | | | | | |

## Experiment 2 - ablatie (invullen)
| Stap | Schema1 F1 | Schema2 F1 | Schema3 F1 | Opmerking |
|---|---|---|---|---|
| 0 baseline | | | | |
| 1 multi_scale | | | | |
| 2 preprocess | | | | |
| 3 nms | | | | |
| 4 remove_contained | | | | |
| 5 label_thresholds | | | | |
| 6 erase_rounds | | | | |

## Experiment 3 - feature matching (invullen)
| Symbolenset | Modus | Schema | TP | FP | FN | F1 | Keypoints per symbool |
|---|---|---|---|---|---|---|---|
| set 1 | single | | | | | | |
| set 1 | multi | | | | | | |
| set 2 (rijk) | single | | | | | | |
| set 2 (rijk) | multi | | | | | | |

## Wat uit het eerdere (voorbereidende) werk al bekend is
Dit komt uit de oude repo `symbol-locator` (branch `copilot/experimenten-overzicht`) en is **geen** meting met deze repo:
- Template matching moet over een groot schaalbereik zoeken: de crops (tot 732 px) zijn veel groter dan de symbolen in het schema.
- Zonder het verwijderen van overlappende/omvattende boxen worden valse treffers binnen grote symbolen gemeld.
- SIFT geeft te weinig keypoints op eenvoudige rechthoekige symbolen (Klep: ~8-17).
- Lowe's ratio test verwerpt symbolen die meerdere keren voorkomen.
- YOLOv8 had een domain gap tussen synthetische en echte schema's; echte gelabelde data en meer epochs hielpen.
