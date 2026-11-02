# 03 - Werkwijze stap voor stap

Alle commando's in PowerShell, vanuit de hoofdmap van de repo met geactiveerde venv.

## Stap 0 - Installatie
```
git clone https://github.com/ArneDevriendt/symbol-detection-experiments.git
cd symbol-detection-experiments
py -3.12 -m venv venv
venv\Scripts\activate
pip install -r requirements.txt
```
GPU-laptop: controleer `python -c "import torch; print(torch.cuda.is_available())"`. Geeft dat `False`, installeer dan de CUDA-build:
```
pip uninstall -y torch torchvision
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124
```
Een nieuwe branch ophalen later: `git stash`, `git fetch`, `git checkout <branch>` (of werk gewoon op `main`).

## Stap 1 - Testschema's en grondwaarheid maken
1. Maak 2 extra schema's: `data/schemas/schema2.png` en `schema3.png`, met dezelfde symbolen (set 1), liefst anders gerangschikt, met andere afmetingen en een paar overlappende of dicht bij elkaar liggende symbolen.
2. Teken voor elk schema de grondwaarheid:
   ```
   python tools/annotate.py data/schemas/schema2.png
   ```
   `A` -> klik 2 hoekpunten -> typ het label in de terminal (exact zoals de bestandsnaam van de crop: `Silo`, `Klep`, ...). `S` bewaart.
3. Schema 1: `python tools/annotate.py data/schemas/schema1.png --load data/ground_truth/schema1.draft.txt`, corrigeer, `S`. (Het concept is door een detector gemaakt en dus niet onafhankelijk.)
4. Teken boxen **consistent**: strak om het symbool, zonder aansluitende leiding.

## Stap 2 - Experiment 1: baseline
```
python exp1_baseline/template_matching.py data/schemas/schema1.png --experiment exp1_template
python exp1_baseline/feature_matching.py  data/schemas/schema1.png --experiment exp1_feature
```
Herhaal voor schema2 en schema3. Noteer de `[info]`-regels (beste score, aantal keypoints).

### YOLO-data voorbereiden
1. Verzamel je gelabelde **trainings**afbeeldingen (`images\`, `labels\`, `classes.txt`; je hebt die al). Geen testschema's!
   Extra gelabeld schema? `python tools/txt_to_yolo.py <afb> <txt> --classes classes.txt --out labels`
2. ```
   python tools/prepare_yolo_dataset.py --images images --labels labels --classes classes.txt --seed 0
   ```
### YOLO trainen: twee keer, zelfde instellingen
```
python exp1_baseline/yolo_train.py --device cpu --name yolo_cpu --epochs 100 --imgsz 1280 --batch 4 --seed 0
python exp1_baseline/yolo_train.py --device 0   --name yolo_gpu --epochs 100 --imgsz 1280 --batch 4 --seed 0
```
(CPU duurt lang; je mag de CPU-training op de werklaptop doen. Kopieer dan `data\yolo_dataset` mee, zodat de split dezelfde is.
Tip: het is eerlijker om de epochs te beperken, bv. 50, als de CPU te traag is - maar gebruik **dezelfde** waarde voor beide.)

### YOLO detecteren
```
python exp1_baseline/yolo_detect.py data/schemas/schema1.png --experiment exp1_yolo_cpu --weights runs/yolo_cpu/weights/best.pt
python exp1_baseline/yolo_detect.py data/schemas/schema1.png --experiment exp1_yolo_gpu --weights runs/yolo_gpu/weights/best.pt
```
Herhaal voor schema2 en schema3. Gebruik dezelfde `--imgsz` als bij het trainen.

## Stap 3 - Experiment 2: template matching verbeteren
```
python exp2_template_improvements/run_ablation.py data/schemas/schema1.png data/schemas/schema2.png data/schemas/schema3.png
```
Kijk naar de samenvattingstabel en naar de afbeeldingen in `results/exp2_step*_*.png`. Stel vragen als:
- Welke stap geeft de grootste winst? (kijk naar FP en FN apart)
- Presteren de drempels (`LABEL_THRESHOLDS`, afgesteld op schema 1) ook op schema 2 en 3?
- "Leave-one-out": zet één stap uit met `--enable` in het enkelvoudige script:
  ```
  python exp2_template_improvements/template_matching_steps.py data/schemas/schema2.png --experiment exp2_without_erase --enable multi_scale,preprocess,nms,remove_contained,label_thresholds
  ```

## Stap 4 - Experiment 3: feature matching met rijke symbolen
1. Maak symbolenset 2 in `data/symbols_set2_rich/` (bestandsnaam = label). Ontwerp symbolen met meer structuur.
2. Controleer het aantal keypoints (`[info] <label>: N keypoints in the symbol`). Streef naar ~30+ per symbool.
3. Maak 2-3 schema's met deze symbolen (bv. `schema_rich1.png`, ...) + grondwaarheid (`tools/annotate.py`).
4. Draai:
   ```
   python exp3_feature_matching_rich_symbols/feature_matching.py data/schemas/schema_rich1.png --experiment exp3_feature_single --mode single
   python exp3_feature_matching_rich_symbols/feature_matching.py data/schemas/schema_rich1.png --experiment exp3_feature_multi  --mode multi
   ```
5. Vergelijk ook symbolenset 1 met `--symbols data/symbols_set1` (zelfde script) om het verschil door de symbolen te tonen.

## Stap 5 - Resultaten verwerken
- Open `results/results.csv` in Excel; filter `label = ALL`; maak een tabel/grafiek per experiment.
- Vul `docs/04_resultaten_logboek.md` in met datum, commit (`git rev-parse --short HEAD`), parameters en observaties.
- Commit je resultaten (`results/`, `data/`) zodat elk experiment herhaalbaar is: `git add -A`, `git commit`, `git push`.

## Veelvoorkomende problemen
| Probleem | Oplossing |
|---|---|
| `No module named common` | Voer scripts uit vanuit de hoofdmap van de repo, zoals hierboven |
| Geen scores, "not scored" | Er ontbreekt `data/ground_truth/<schemanaam>.txt` |
| Baseline template matching geeft 0 treffers | Verwacht: crops zijn groter dan de symbolen in het schema (schaal 1.0). Dat is precies wat stap 1 oplost |
| YOLO `Weights not found` | Eerst trainen; `runs/` zit niet in Git |
| Windows `RuntimeError ... start a new process` | `yolo_train.py` heeft de `__main__`-beveiliging al; draai het als script, niet in een notebook |
| `pip` bouwt pyyaml niet | Python te nieuw: gebruik 3.12 |
