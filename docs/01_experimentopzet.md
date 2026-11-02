# 01 - Experimentopzet

## 1. Onderzoeksvraag
Hoe goed kunnen drie technieken **alle symbolen in een industrieel schema lokaliseren**: template matching,
feature matching (SIFT) en deep learning (YOLOv8)?

## 2. Data
| Wat | Waar | Opmerking |
|---|---|---|
| Symbolenset 1 | `data/symbols_set1/` | 5 crops: Lift, Silo, Ketting, Klep, Klepkast. Bestandsnaam = label (`Klep_2.png` -> label `Klep`) |
| Symbolenset 2 ("rijk") | `data/symbols_set2_rich/` | nog te maken: symbolen met meer details/features, voor experiment 3 |
| Testschema's | `data/schemas/` | `schema1.png` (aanwezig) + 2 extra handgemaakte schema's die jij maakt (`schema2.png`, `schema3.png`) |
| Grondwaarheid | `data/ground_truth/<schemanaam>.txt` | per lijn: `label x y breedte hoogte` (pixels). Handgemaakt met `tools/annotate.py` |
| YOLO-trainingsdata | `data/yolo_dataset/` | gemaakt door `tools/prepare_yolo_dataset.py`, niet in Git |

**Regel 1:** testschema's mogen **nooit** in de YOLO-trainingsdata zitten (anders meet je geheugen, geen generalisatie).
**Regel 2:** tijdens het afstellen van parameters (drempels) gebruik je liefst **één** schema; test dan op de andere. Je
`LABEL_THRESHOLDS` in experiment 2 zijn afgesteld op schema 1: op schema 2 en 3 zie je of dat generaliseert.

## 3. Metrieken (`common/evaluation.py`)
Een detectie is een **TP** als ze hetzelfde label heeft als een grondwaarheid-box en **IoU >= 0.5** (standaard), en die
box nog niet gematcht is. Alles anders is **FP**; niet-gematchte grondwaarheid is **FN**.

- precision = TP / (TP + FP) : hoeveel van wat gemeld wordt is juist
- recall = TP / (TP + FN) : hoeveel van wat er staat wordt gevonden
- F1 = harmonisch gemiddelde

Daarnaast: **uitvoeringstijd** (kolom `seconds`) en voor YOLO de trainingstijd en val-mAP (`results/yolo_training.csv`).

## 4. De experimenten

### Experiment 1 - baseline (symbolenset 1)
Doel: de drie technieken op hun eenvoudigst naast elkaar.
- **Template matching**: grijswaarden, schaal 1.0, drempel 0.6, geen enkele nabewerking.
- **Feature matching**: standaard SIFT, Lowe ratio-test 0.75, homografie, maximaal één box per symbool.
- **YOLOv8**: twee trainingen met **identieke** instellingen (model, epochs, imgsz, batch, seed, split), enkel `--device cpu` vs `--device 0`.
  Vergelijk trainingstijd en detectiescores. (Resultaten kunnen licht verschillen door numerieke verschillen CPU/GPU.)

Verwachting (hypothese, te toetsen): feature matching werkt niet (te weinig features), template matching scoort laag, YOLO scoort het best.

### Experiment 2 - template matching verbeteren
Cumulatieve ablatie: stap 0 = baseline, daarna per stap één verbetering bij:

| Stap | Naam | Wat |
|---|---|---|
| 1 | `multi_scale` | 37 schalen (0.15x-2.4x) |
| 2 | `preprocess` | omkeren + vervagen |
| 3 | `nms` | overlappende boxen weghalen (hoogste score wint) |
| 4 | `remove_contained` | boxen binnen een grotere box met vergelijkbare score weghalen |
| 5 | `label_thresholds` | eigen drempel per label |
| 6 | `erase_rounds` | gevonden symbolen wit schilderen en opnieuw zoeken |

Voorbeeld van wat je kan verwachten (op schema 1 met de concept-grondwaarheid, dus enkel illustratief):
F1 stijgt van 0.00 (stap 0) via 0.01 (stap 1-2: duizenden dubbele treffers) naar 0.28 (NMS), 0.67 (remove_contained) en 1.00 (drempels).
Dit toont dat **de nabewerking** (overlap) minstens even belangrijk is als de matching zelf.
De volgorde van stappen verandert je conclusie niet automatisch: wil je dat onderzoeken, pas `STEP_NAMES` aan
(of doe een "leave-one-out": alle stappen behalve één).

### Experiment 3 - feature matching op symbolen met meer features
Maak symbolenset 2: symbolen met meer structuur (tekst, verschillende vormen, vullingen, schuine lijnen, patronen).
Een goed symbool heeft **minstens ~30 SIFT-keypoints**; het script print dat aantal per symbool.
- `--mode single` = baseline (zoals exp. 1)
- `--mode multi` = alle instanties (distance tolerance i.p.v. Lowe, RANSAC, keypoints verwijderen)

Vergelijk: set 1 vs set 2, en `single` vs `multi`. Zo toon je dat de techniek niet slecht is, maar afhankelijk van het type symbool.

## 5. Bedreigingen voor de geldigheid (in je thesis vermelden)
- Weinig en eenvoudige testschema's (3): resultaten zijn indicatief, geen statistisch bewijs.
- Drempels afgesteld op één schema (overfitting op schema 1).
- Eigen, deels synthetische data; echte P&ID's kunnen andere resultaten geven.
- Grondwaarheid is handgemaakt: kleine afwijkingen in boxgrootte beïnvloeden IoU (symbolen met lange dunne vorm, zoals Ketting, zijn gevoelig).
- YOLO: één seed per run; herhaal met meerdere seeds (`--seed`) voor een idee van de spreiding.
