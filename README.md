# Stranded Capacity — reproduction (DEEPL, M2 Sorbonne)

Reproduction et réimplémentation partielle du papier ICLR 2027 #39414
« Stranded Capacity », restreint à **YOLOv11-L sur VisDrone2019-DET** :
baseline 640, les trois étapes de la transformation, et le modèle final
R-YOLOv11-L à 960.

## Structure

| Dossier | Rôle |
|---|---|
| `39414_Stranded_Capacity_Deep_P_Supplementary Material/` | code des auteurs, **non modifié** (R-YOLO, R-D-FINE) |
| `reproduction/` | notre code : dérivation des largeurs, réseau PyTorch, transfert de poids, évaluation |
| `experiments/` | nos yamls et scripts qui appellent le code des auteurs (`configs/`, `scripts/`, `results/`) |

Le code des auteurs fait référence. Nos variantes d'architecture vivent dans
`experiments/configs/` et sont passées à leur `train.py` ; `reproduction/` ne
contient que ce que nous réécrivons nous-mêmes.

## Cibles (Table 5, VisDrone, AP50)

| Config | Input | Params | GFLOPs | AP50 |
|---|---|---|---|---|
| YOLOv11-L baseline | 640 | 25,29 M | 86,6 | 35,1 |
| Step 1 (tête P2 seule) | 640 | 9,16 M | 74,4 | 37,4 |
| Step 2 (compression canaux) | 640 | 1,36 M | 36,2 | 36,8 |
| Step 3 = R-YOLOv11-L | 960 | 0,99 M | 46,6 | 41,5 |
| Contrôle négatif (baseline) | 960 | 25,29 M | 196,5 | 40,8 |

## Reproduction

```bash
pip install -r "39414_Stranded_Capacity_Deep_P_Supplementary Material/R-YOLO/requirements.txt"

# VisDrone2019-DET au format YOLO (images/ + labels/), dataset yaml hors dépôt
python "39414_Stranded_Capacity_Deep_P_Supplementary Material/R-YOLO/train.py" \
  --data /chemin/absolu/visdrone.yaml \
  --model experiments/configs/r-yolo11-l.yaml \
  --imgsz 960 --epochs 300 --batch 8 --seed 0
```

## Statut

- [x] modèle final construit avec leur code : 997 850 params, 45,87 GFLOPs
- [ ] yamls baseline / 4 têtes / Step 1 / Step 2
- [ ] E1–E3, 3 seeds
- [ ] réimplémentation PyTorch + transfert de poids

## Licences et attribution

`39414_Stranded_Capacity_Deep_P_Supplementary Material/` est repris tel quel
depuis le matériel supplémentaire de la soumission ; ses licences d'origine
s'appliquent (R-YOLO s'appuie sur Ultralytics 8.3.180, AGPL-3.0 — voir les
fichiers `LICENSE` inclus). Le reste du dépôt doit rester compatible avec
cette licence ; AGPL-3.0 est recommandée pour l'ensemble.
Le PDF du papier n'est pas versionné.
