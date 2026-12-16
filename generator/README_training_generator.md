# Tumor surrogate – tanítóadat-generátor

Ez a program a `phase2_training_recipe` alapján generál virtuális egereket, dózisterveket és a korábban reprodukált ODE-modell segítségével 105 napos tumortérfogat-idősorokat.

## Mi kerül egy mintába?

- komponens: `sensitive` vagy `resistant`
- paraméterek: `a, b, n, w, ED50, c, k1, k2, x10`
- dózisterv típusa: `spread`, `trend` vagy `holiday`
- `total_dose`
- `doses[105]`
- `tumor_volume[105]`
- `log10_tumor_volume[105]` – 1e-3 mm³-nél padlózva, a kiértékelési recepthez igazítva
- `survival` – igaz, ha a teljes tumortérfogat minden napon 2000 mm³ alatt marad
- opcionálisan `states[105,4]` – `x1,x2,x3,x4`

## Ajánlott formátum: HDF5 (`.h5`)

A JSON-nál jóval kisebb és gyorsabb, natívan tárol tömböket, és nem kell több száz Excel-oszlop. PyTorch/TensorFlow tanításhoz könnyen szeletelhető.

## Telepítés

```bash
pip install numpy scipy h5py
```

## Példa – 1000 minta

```bash
python training_data_generator.py \
  --samples 1000 \
  --output training_1000.h5 \
  --distribution-csv distribution_table.csv \
  --seed 12345 \
  --inspect
```

## Példa – 20 000 minta több processzorral

Windows alatt is a teljes `.py` fájlt futtasd terminálból:

```bash
python training_data_generator.py \
  --samples 20000 \
  --output training_20000.h5 \
  --distribution-csv distribution_table.csv \
  --seed 12345 \
  --workers 6 \
  --batch-size 200 \
  --inspect
```

Ha Jupyter Notebookból dolgozol, kezdetben használd a `--workers 1` beállítást, mert a multiprocessing notebook-környezetben problémásabb lehet.

## JSONL kimenet

Ha emberileg is könnyen megnyitható fájlt szeretnél:

```bash
python training_data_generator.py \
  --samples 100 \
  --output training_100.jsonl \
  --format jsonl \
  --distribution-csv distribution_table.csv
```

Nagy tanítóhalmazra viszont a HDF5 ajánlott.

## HDF5 beolvasása Pythonban

```python
import h5py

with h5py.File("training_20000.h5", "r") as f:
    parameters = f["parameters"][:]            # (N, 9)
    doses = f["doses"][:]                     # (N, 105)
    targets = f["log10_tumor_volume"][:]      # (N, 105)
    survival = f["survival"][:]               # (N,)

print(parameters.shape, doses.shape, targets.shape)
```

A neurális háló bemenete például összeállítható a 9 paraméterből és a 105 dózisból; a célérték a `log10_tumor_volume`.

## Fontos

A tanári 12 referenciaegeret (`T01`–`T12`) ne keverd a generált tanítóadatok közé. Ezeket érdemes teljesen külön, külső tesztkészletként megtartani.
