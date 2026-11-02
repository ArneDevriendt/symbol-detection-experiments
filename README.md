# Symboolherkenning in industriële schema's - experimenten

Thesis-opzet: **drie technieken naast elkaar** op dezelfde symbolenset en dezelfde testschema's, met een
objectieve score (precision / recall / F1) tegenover handgemaakte grondwaarheid.

| Experiment | Map | Vraag |
|---|---|---|
| 1 | `exp1_baseline/` | Hoe goed scoren de **eenvoudigste** versies van template matching, feature matching en YOLOv8 (CPU vs GPU training) op symbolenset 1? |
| 2 | `exp2_template_improvements/` | Hoeveel beter wordt template matching als je **stap voor stap** verbeteringen toevoegt (schalen, voorbewerking, overlap weghalen, ...)? |
| 3 | `exp3_feature_matching_rich_symbols/` | Wat kan feature matching als de symbolen **meer features** hebben (symbolenset 2)? |

## Mappen

```
common/      gedeelde code: boxen, evaluatie (precision/recall/F1), tekenen, command-line runner
exp1_baseline/                  template_matching.py, feature_matching.py, yolo_train.py, yolo_detect.py
exp2_template_improvements/     template_matching_steps.py (stappen aan/uit), run_ablation.py (alle stappen + score)
exp3_feature_matching_rich_symbols/   feature_matching.py (--mode single | multi)
tools/       annotate.py (grondwaarheid tekenen), txt_to_yolo.py, prepare_yolo_dataset.py
data/        symbols_set1/ (je 5 crops), symbols_set2_rich/ (nieuwe set), schemas/, ground_truth/
results/     uitvoer: results.csv (alle scores), yolo_training.csv, geannoteerde afbeeldingen
docs/        uitleg (Nederlands)
```

## Installatie (Windows, PowerShell)

Python **3.12** (niet nieuwer).
```
git clone https://github.com/ArneDevriendt/symbol-detection-experiments.git
cd symbol-detection-experiments
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
Voor de GPU-training: installeer de CUDA-versie van PyTorch (zie `docs/03_werkwijze_stap_voor_stap.md`).

## Snelstart (staat al klaar: symbolenset 1 + schema1)

```
python exp1_baseline/template_matching.py data/schemas/schema1.png --experiment exp1_template
python exp1_baseline/feature_matching.py  data/schemas/schema1.png --experiment exp1_feature
python exp2_template_improvements/run_ablation.py data/schemas/schema1.png
```
Scores komen in `results/results.csv`. Ze verschijnen pas als er een **handgemaakte** grondwaarheid bestaat in
`data/ground_truth/<schemanaam>.txt`.

> **Let op:** `data/ground_truth/schema1.draft.txt` is een *concept* dat een detector gegenereerd heeft (niet handgemaakt).
> Open het met `python tools/annotate.py data/schemas/schema1.png --load data/ground_truth/schema1.draft.txt`,
> corrigeer het en sla op als `schema1.txt`. Pas dán zijn de scores betrouwbaar.

## Documentatie
1. [`docs/01_experimentopzet.md`](docs/01_experimentopzet.md) - opzet, eerlijkheid van de vergelijking, metrieken
2. [`docs/02_code_uitleg.md`](docs/02_code_uitleg.md) - wat elk bestand doet en hoe ze samenhangen
3. [`docs/03_werkwijze_stap_voor_stap.md`](docs/03_werkwijze_stap_voor_stap.md) - wat je in welke volgorde moet doen
4. [`docs/04_resultaten_logboek.md`](docs/04_resultaten_logboek.md) - sjabloon om resultaten en observaties in te vullen
