from operator import index
import os
import time
import h5py
import numpy as np
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import csv
from torch.utils.data import TensorDataset, DataLoader

# ============================================================
# PROJEKT MAPPÁK ÉS FÁJLÚTVONALAK
# ============================================================
# A hálógenerátorok a `network generators` mappában maradnak, de a tanító-
# és validációs adatok mindig a projekt `adat` mappájából érkeznek. A kész
# .pt modelleket a `neural_networks`, az elemző CSV-ket pedig kizárólag a
# `neural_networks/analitics` mappába mentjük.
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_DIR = os.path.dirname(SCRIPT_DIR)
DATA_DIR = os.path.join(PROJECT_DIR, "adat")
NEURAL_NETWORKS_DIR = os.path.join(PROJECT_DIR, "neural_networks")
ANALYTICS_DIR = os.path.join(NEURAL_NETWORKS_DIR, "analitics")

os.makedirs(NEURAL_NETWORKS_DIR, exist_ok=True)
os.makedirs(ANALYTICS_DIR, exist_ok=True)

DATA_FILE = os.path.join(DATA_DIR, "50K_training_data_seed_12345.h5")
# A projektben ez az 1K, más seedből generált fájl szolgál validációra/tesztre.
TEST_DATA_FILE = os.path.join(DATA_DIR, "1K_training_data_seed11111.h5")
MODEL_FILE = os.path.join(NEURAL_NETWORKS_DIR, "tumor_mlp_model.pt")

FINE_TUNED_MODEL_FILE = os.path.join(
    NEURAL_NETWORKS_DIR,
    "tumor_mlp_model_finetuned.pt"
)

FINE_TUNE_FILES = [
    os.path.join(DATA_DIR, "1K_extreme_training_data_seed11111.h5"),
    os.path.join(DATA_DIR, "1K_segmented_training_data_seed11111.h5"),
    os.path.join(DATA_DIR, "1K_U_training_data_seed11111.h5"),
    os.path.join(DATA_DIR, "1K_zigzag_training_data_seed11111.h5")
]

# ============================================================
# TANÍTÁSI HIPERPARAMÉTEREK
# ============================================================
# Ezek szabályozzák, hányszor látja a háló az adatokat, mekkora batch-ekkel
# dolgozik, milyen gyorsan változnak a súlyok, illetve hány független modellt
# tanítunk. A TRAIN_RUNS modellek közül a validációs MSE alapján választjuk
# ki és mentjük el a legjobbat.
EPOCHS = 100
FINE_TUNE_EPOCHS = 30
BATCH_SIZE = 256
LEARNING_RATE = 0.001
FINE_TUNE_LEARNING_RATE = 0.0001
RANDOM_SEED = 42
TRAIN_RUNS = 20

FINE_TUNE = False  # Set to True to fine-tune the model on additional datasets

# ============================================================
# SZÁMÍTÁSI ESZKÖZ KIVÁLASZTÁSA
# ============================================================
# Ha elérhető CUDA-kompatibilis GPU, a PyTorch azon végzi a mátrixműveleteket;
# ellenkező esetben automatikusan CPU-ra esik vissza. Ez csak a sebességet
# befolyásolja, a háló logikáját nem.
if torch.cuda.is_available():
    device = torch.device("cuda")
else:
    device = torch.device("cpu")

print("Használt eszköz:", device)
if device.type == "cuda":
    print("GPU:", torch.cuda.get_device_name(0))
else:
    print("CPU szálak:", os.cpu_count())

# ============================================================
# 50K TANÍTÓADAT BETÖLTÉSE ÉS NORMALIZÁLÁSA
# ============================================================
# A 9 betegparamétert és a 105 napi dózist egy 114 elemű bemenetté fűzzük.
# A normalizálási átlagot és szórást csak a tanítóhalmazból számoljuk, majd
# ugyanezeket az értékeket használjuk validációnál és későbbi tesztelésnél.
print("\nAdatok betöltése...")

with h5py.File(DATA_FILE, "r") as f:
    parameters = f["parameters"][:].astype(np.float32)
    doses = f["doses"][:].astype(np.float32)
    targets = f["log10_tumor_volume"][:].astype(np.float32)

X = np.concatenate([parameters, doses], axis=1)
Y = targets

print("Bemenet alakja:", X.shape)
print("Kimenet alakja:", Y.shape)

input_mean = X.mean(axis=0, keepdims=True)
input_std = X.std(axis=0, keepdims=True)
input_std[input_std < 1e-8] = 1.0

X = (X - input_mean) / input_std

X_tensor = torch.from_numpy(X)
Y_tensor = torch.from_numpy(Y)
dataset = TensorDataset(X_tensor, Y_tensor)

# ============================================================
# 1K VALIDÁCIÓS ADAT BETÖLTÉSE
# ============================================================
# Ez a külön seedből készült készlet nem vesz részt a súlyok tanításában.
# A több független futás végén ezen mérjük meg az MSE-t, és az a háló nyer,
# amelyik ezen a nem látott adaton a legkisebb hibát éri el.

# Ezt a készletet nem használjuk tanításra.
# A TRAIN_RUNS darab független tanítás közül ezzel választjuk ki a legjobbat.

with h5py.File(TEST_DATA_FILE, "r") as f:
    validation_parameters = f["parameters"][:].astype(np.float32)
    validation_doses = f["doses"][:].astype(np.float32)
    validation_targets = f["log10_tumor_volume"][:].astype(np.float32)

X_validation = np.concatenate(
    [validation_parameters, validation_doses],
    axis=1
)

# Ugyanazt a normalizálást használjuk, amit az 50K training adaton számoltunk.
X_validation = (X_validation - input_mean) / input_std

X_validation_tensor = torch.from_numpy(X_validation).to(device)
Y_validation_tensor = torch.from_numpy(validation_targets).to(device)



# ============================================================
# BATCH-ELT TANÍTÓADAT-BETÖLTŐ
# ============================================================
# A DataLoader 256-os csomagokban adja át az adatokat a hálónak, és minden
# epoch elején megkeveri a sorrendet. GPU esetén a pin_memory gyorsíthatja
# az adatok CPU-ról GPU-ra másolását.
train_loader = DataLoader(
    dataset,
    batch_size=BATCH_SIZE,
    shuffle=True,
    num_workers=0,
    pin_memory=(device.type == "cuda")
)

# ============================================================
# MLP HÁLÓ ARCHITEKTÚRÁJA
# ============================================================
# A háló 114 bemenetből (9 paraméter + 105 dózis) 105 kimenetet készít,
# vagyis egyszerre becsüli a teljes 105 napos log10 tumortérfogat-görbét.
# A köztes lineáris rétegek és GELU aktivációk tanulják meg az ODE-szimulátor
# nemlineáris bemenet-kimenet kapcsolatának közelítését.
class TumorMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(
            nn.Linear(114, 768),
            nn.GELU(),
            nn.Linear(768, 512),
            nn.GELU(),
            nn.Linear(512, 256),
            nn.GELU(),
            nn.Linear(256, 128),
            nn.GELU(),
            nn.Linear(128, 105)
        )

    def forward(self, x):
        return self.network(x)

# A hibafüggvényt minden modell ugyanúgy használja.
loss_function = nn.MSELoss()

# Példamodell az architektúra és a paraméterszám kiírásához.
# A tényleges tanításnál minden run új TumorMLP példányt kap.
model = TumorMLP().to(device)

print("\nModell:")
print(model)

trainable_parameters = sum(
    p.numel() for p in model.parameters() if p.requires_grad
)
print("Tanítható paraméterek száma:", trainable_parameters)


# ============================================================
# MEGLÉVŐ MODELL BETÖLTÉSE / OPCIONÁLIS FINE-TUNING
# ============================================================
# Ha már létezik alapmodell, nem tanítjuk újra nulláról. Betöltjük a súlyait
# és a hozzá tartozó normalizálási adatokat. FINE_TUNE=True esetén a négy
# speciális adathalmazzal finomhangoljuk, majd külön .pt fájlba mentjük.
if os.path.exists(MODEL_FILE):
    print("\nMeglévő modell található, betöltés...")

    checkpoint = torch.load(
        MODEL_FILE,
        map_location=device
    )

    model.load_state_dict(checkpoint["model_state_dict"])

    input_mean = checkpoint["input_mean"].cpu().numpy()
    input_std = checkpoint["input_std"].cpu().numpy()

    print("Modell betöltve:", MODEL_FILE)

    MODEL_TO_TEST = MODEL_FILE

    if FINE_TUNE:
        print("\nFinomhangolás indul...\n")
        all_parameters = []
        all_doses = []
        all_targets = []

        for file_name in FINE_TUNE_FILES:

            print("Betöltés:", file_name)

            with h5py.File(file_name, "r") as f:

                all_parameters.append(
                    f["parameters"][:].astype(np.float32)
                )

                all_doses.append(
                    f["doses"][:].astype(np.float32)
                )

                all_targets.append(
                    f["log10_tumor_volume"][:].astype(np.float32)
                )

        parameters = np.concatenate(
            all_parameters,
            axis=0
        )

        doses = np.concatenate(
            all_doses,
            axis=0
        )

        targets = np.concatenate(
            all_targets,
            axis=0
        )

        X = np.concatenate(
            [parameters, doses],
            axis=1
        )

        Y = targets
        X = (X - input_mean) / input_std
        X_tensor = torch.from_numpy(X)
        Y_tensor = torch.from_numpy(Y)

        dataset = TensorDataset(
            X_tensor,
            Y_tensor
        )

        train_loader = DataLoader(
            dataset,
            batch_size=BATCH_SIZE,
            shuffle=True,
            num_workers=0,
            pin_memory=(device.type == "cuda")
        )

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=FINE_TUNE_LEARNING_RATE
        )

        for epoch in range(1, FINE_TUNE_EPOCHS + 1):

            model.train()

            total_train_loss = 0.0

            for X_batch, Y_batch in train_loader:

                X_batch = X_batch.to(
                    device,
                    non_blocking=True
                )

                Y_batch = Y_batch.to(
                    device,
                    non_blocking=True
                )

                optimizer.zero_grad()

                prediction = model(X_batch)

                loss = loss_function(
                    prediction,
                    Y_batch
                )

                loss.backward()

                optimizer.step()

                total_train_loss += (
                    loss.item()
                    * X_batch.size(0)
                )

            average_train_loss = (
                total_train_loss
                / len(dataset)
            )

            print(
                f"Fine-tuning epoch "
                f"{epoch}/{FINE_TUNE_EPOCHS} | "
                f"loss = {average_train_loss:.6f}"
            )

        torch.save(
            {
                "model_state_dict":
                    model.state_dict(),

                "input_mean":
                    torch.from_numpy(input_mean),

                "input_std":
                    torch.from_numpy(input_std),

                "fine_tune_loss":
                    average_train_loss
            },
            FINE_TUNED_MODEL_FILE
        )
        MODEL_TO_TEST = FINE_TUNED_MODEL_FILE

else:
    # ========================================================
    # TÖBB FÜGGETLEN MODELL TANÍTÁSA ÉS A LEGJOBB KIVÁLASZTÁSA
    # ========================================================
    # Ha nincs mentett alapmodell, TRAIN_RUNS darab új háló indul egymástól
    # független, véletlen kezdeti súlyokkal. Mindegyik ugyanazt az 50K train
    # adatot kapja, majd az 1K validációs készleten mért MSE alapján csak a
    # legjobb háló kerül a végleges MODEL_FILE fájlba.
    print("\nNincs meglévő alapmodell, több független tanítás indul...\n")
    start_time = time.time()

    best_validation_loss = float("inf")
    best_train_loss = float("inf")
    best_run = 0

    for run in range(1, TRAIN_RUNS + 1):

        print(f"\n{'=' * 60}")
        print(f"MODELL {run}/{TRAIN_RUNS} TANÍTÁSA")
        print(f"{'=' * 60}")

        # Minden run teljesen új, véletlen kezdeti súlyokkal indul.
        model = TumorMLP().to(device)

        optimizer = torch.optim.Adam(
            model.parameters(),
            lr=LEARNING_RATE
        )

        final_train_loss = None

        for epoch in range(1, EPOCHS + 1):
            model.train()
            total_train_loss = 0.0

            for X_batch, Y_batch in train_loader:
                X_batch = X_batch.to(device, non_blocking=True)
                Y_batch = Y_batch.to(device, non_blocking=True)

                optimizer.zero_grad()
                prediction = model(X_batch)
                loss = loss_function(prediction, Y_batch)
                loss.backward()
                optimizer.step()

                total_train_loss += loss.item() * X_batch.size(0)

            final_train_loss = total_train_loss / len(dataset)

            print(
                f"Run {run:2d}/{TRAIN_RUNS} | "
                f"Epoch {epoch:3d}/{EPOCHS} | "
                f"train loss = {final_train_loss:.6f}"
            )

        # Kiértékelés az 1K, tanításban nem használt adaton.
        model.eval()

        with torch.no_grad():
            validation_predictions = model(X_validation_tensor)
            validation_loss = loss_function(
                validation_predictions,
                Y_validation_tensor
            ).item()

        print(
            f"Run {run} kész | "
            f"train loss = {final_train_loss:.6f} | "
            f"validation MSE = {validation_loss:.6f}"
        )

        # Csak a validation MSE alapján eddigi legjobb modellt mentjük.
        if validation_loss < best_validation_loss:
            best_validation_loss = validation_loss
            best_train_loss = final_train_loss
            best_run = run

            torch.save(
                {
                    "model_state_dict": model.state_dict(),
                    "input_mean": torch.from_numpy(input_mean),
                    "input_std": torch.from_numpy(input_std),
                    "best_train_loss": best_train_loss,
                    "validation_loss": best_validation_loss,
                    "best_run": best_run
                },
                MODEL_FILE
            )

            print(
                f"-> Új legjobb modell: run {best_run}, "
                f"validation MSE = {best_validation_loss:.6f}"
            )

    MODEL_TO_TEST = MODEL_FILE

    elapsed_time = time.time() - start_time

    print("\n" + "=" * 60)
    print("LEGJOBB MODELL")
    print("=" * 60)
    print(f"Run: {best_run}/{TRAIN_RUNS}")
    print(f"Train loss: {best_train_loss:.6f}")
    print(f"Validation MSE: {best_validation_loss:.6f}")
    print(f"Teljes futási idő: {elapsed_time / 60:.2f} perc")
    print(f"Mentett modell: {MODEL_FILE}")

    # Biztosan a kiválasztott legjobb modellt használjuk tovább.
    checkpoint = torch.load(
        MODEL_FILE,
        map_location=device
    )

    model = TumorMLP().to(device)
    model.load_state_dict(checkpoint["model_state_dict"])
    model.eval()



# ============================================================
# A KIVÁLASZTOTT MODELL KIÉRTÉKELÉSE
# ============================================================
# A mentett legjobb (vagy fine-tuned) modellt ugyanazon 1K külön készleten
# újra lefuttatjuk, majd kiszámítjuk az MSE-t és a könnyebben értelmezhető
# relatív hibamutatókat. A háló kimenete log10 skálán van, ezért az eredeti
# tumortérfogatokhoz 10 hatványozással térünk vissza.
print("\nTesztadatok betöltése...")

with h5py.File(TEST_DATA_FILE, "r") as f:
    test_parameters = f["parameters"][:].astype(np.float32)
    test_doses = f["doses"][:].astype(np.float32)
    test_targets = f["log10_tumor_volume"][:].astype(np.float32)

X_test = np.concatenate(
    [test_parameters, test_doses],
    axis=1
)
X_test = (X_test - input_mean) / input_std

X_test_tensor = torch.from_numpy(X_test).to(device)
Y_test_tensor = torch.from_numpy(test_targets).to(device)

checkpoint = torch.load(
    MODEL_TO_TEST,
    map_location=device
)

model.load_state_dict(checkpoint["model_state_dict"])
model.eval()

with torch.no_grad():
    test_predictions = model(X_test_tensor)

test_loss = loss_function(
    test_predictions,
    Y_test_tensor
)

print("Teszt MSE:", test_loss.item())

# ============================================================
# TESZT EREDMÉNYEK KIÉRTÉKELÉSE
# ============================================================

# A háló log10(tumortérfogat) értékeket ad vissza.
# Ezeket visszaalakítjuk valódi mm^3 tumortérfogatra.

predicted_volume = torch.pow(10.0, test_predictions)
real_volume = torch.pow(10.0, Y_test_tensor)


# Relatív hiba:
# |becsült - valódi| / valódi
#
# A clamp megakadályozza a nullával való osztást nagyon kis értékeknél.

relative_error = (
    torch.abs(predicted_volume - real_volume)
    / torch.clamp(torch.abs(real_volume), min=1e-12)
)

relative_error_percent = relative_error * 100


# Összes 1000 beteg összes 105 napjának hibája

mean_relative_error = relative_error_percent.mean().item()
median_relative_error = relative_error_percent.median().item()
max_relative_error = relative_error_percent.max().item()


# Megnézzük, hogy az összes előrejelzett pont hány százaléka
# esik különböző hibahatárokon belül.

within_1_percent = (
    (relative_error_percent <= 1).float().mean().item() * 100
)

within_5_percent = (
    (relative_error_percent <= 5).float().mean().item() * 100
)

within_10_percent = (
    (relative_error_percent <= 10).float().mean().item() * 100
)


print("\n--- Teszt eredmények ---")

print(f"Átlagos relatív hiba: {mean_relative_error:.3f}%")
print(f"Medián relatív hiba: {median_relative_error:.3f}%")
print(f"Maximális relatív hiba: {max_relative_error:.3f}%")

print(f"1%-on belüli előrejelzések: {within_1_percent:.2f}%")
print(f"5%-on belüli előrejelzések: {within_5_percent:.2f}%")
print(f"10%-on belüli előrejelzések: {within_10_percent:.2f}%")


# ============================================================
# ODE vs NEURÁLIS HÁLÓ GRAFIKONOK
# ============================================================

# GPU tensor -> CPU numpy tömb

predicted_volume_np = predicted_volume.cpu().numpy()
real_volume_np = real_volume.cpu().numpy()


# ============================================================
# PÁCIENSENKÉNTI STATISZTIKÁK KIMENTÉSE
# ============================================================
# Minden validációs pácienshez külön összegyűjtjük a hibamutatókat, a dózis
# jellemzőit és a referencia-görbe fontos pontjait. A teljes táblázat és a
# 20% feletti átlaghibájú esetek külön CSV-be kerülnek az analitics mappába.


PARAMETER_NAMES = [
    "a", "b", "n", "w", "ED50",
    "c", "k1", "k2", "x10"
]

relative_error_np = relative_error_percent.cpu().numpy()

statistics_file = os.path.join(
    ANALYTICS_DIR,
    "test_patient_statistics.csv"
)

bad_cases_file = os.path.join(
    ANALYTICS_DIR,
    "bad_cases_over_20_percent.csv"
)

all_rows = []
bad_rows = []

for i in range(len(test_parameters)):

    true_curve = real_volume_np[i]
    predicted_curve = predicted_volume_np[i]

    mean_error = relative_error_np[i].mean()
    median_error = np.median(relative_error_np[i])
    max_error = relative_error_np[i].max()

    total_dose = test_doses[i].sum()
    max_dose = test_doses[i].max()
    number_of_doses = np.count_nonzero(test_doses[i])

    # A referencia görbe néhány jellemzője
    maximum_volume = true_curve.max()
    minimum_volume = true_curve.min()

    maximum_day = int(np.argmax(true_curve))
    minimum_day = int(np.argmin(true_curve))

    final_volume = true_curve[-1]

    row = {
        "patient": i + 1,
        "mean_error_percent": mean_error,
        "median_error_percent": median_error,
        "max_error_percent": max_error,

        "total_dose": total_dose,
        "max_dose": max_dose,
        "number_of_doses": number_of_doses,

        "maximum_volume": maximum_volume,
        "maximum_day": maximum_day,
        "minimum_volume": minimum_volume,
        "minimum_day": minimum_day,
        "final_volume": final_volume
    }

    # Páciensparaméterek hozzáadása
    for j, parameter_name in enumerate(PARAMETER_NAMES):
        row[parameter_name] = test_parameters[i][j]

    all_rows.append(row)

    if mean_error > 20:
        bad_rows.append(row)


fieldnames = list(all_rows[0].keys())

with open(
    statistics_file,
    "w",
    newline="",
    encoding="utf-8"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames,
        delimiter=";"
    )

    writer.writeheader()
    writer.writerows(all_rows)


with open(
    bad_cases_file,
    "w",
    newline="",
    encoding="utf-8-sig"
) as file:

    writer = csv.DictWriter(
        file,
        fieldnames=fieldnames
    )

    writer.writeheader()
    writer.writerows(bad_rows)


print(
    f"\n20% feletti esetek száma: "
    f"{len(bad_rows)} / {len(all_rows)}"
)

print("Statisztika mentve:", statistics_file)
print("Rossz esetek mentve:", bad_cases_file)


# ============================================================
# INTERAKTÍV TESZTPÁCIENS NÉZET
# ============================================================
# Az ablakban az ODE referencia és a neurális háló becslése látható ugyanazon
# logaritmikus tengelyen. A bal/jobb nyíllal lehet végiglépkedni az 1K eset
# között, a cím pedig az adott páciens több hibamutatóját is megjeleníti.


predicted_volume_np = predicted_volume.cpu().numpy()
real_volume_np = real_volume.cpu().numpy()

patient_index = 0

fig, ax = plt.subplots(figsize=(10, 5))


def draw_patient(index):
    
    ax.clear()

    patient_mean_error = relative_error_percent[index].mean().item()

    patient_median_error = relative_error_percent[index].median().item()

    patient_log_mae = torch.mean(
        torch.abs(
            test_predictions[index] - Y_test_tensor[index]
        )
    ).item()

    typical_factor = 10 ** patient_log_mae


    ax.set_title(
        f"Tesztpáciens {index + 1} / {len(real_volume_np)}\n"
        f"Átlagos relatív hiba: {patient_mean_error:.2f}% | "
        f"Medián: {patient_median_error:.2f}% | "
        f"log10 MAE: {patient_log_mae:.3f} | "
        f"Tipikus eltérés: ×{typical_factor:.2f}"
    )
    
    ax.plot(
        real_volume_np[index],
        label="ODE referencia"
    )

    ax.plot(
        predicted_volume_np[index],
        label="Neurális háló"
    )

    ax.set_xlabel("Nap")
    ax.set_ylabel("Tumortérfogat [mm³]")

    #ax.set_title(
    #    f"Tesztpáciens {index + 1} / {len(real_volume_np)}"
    #)

    ax.set_yscale("log")

    ax.legend()
    ax.grid()

    fig.canvas.draw()


def on_key(event):

    global patient_index

    if event.key == "right":

        patient_index += 1

        if patient_index >= len(real_volume_np):
            patient_index = 0

        draw_patient(patient_index)

    elif event.key == "left":

        patient_index -= 1

        if patient_index < 0:
            patient_index = len(real_volume_np) - 1

        draw_patient(patient_index)


fig.canvas.mpl_connect(
    "key_press_event",
    on_key
)

draw_patient(patient_index)

plt.show()