import os
import numpy as np
import matplotlib.pyplot as plt
import pprint
import pandas as pd

out_dir = "fehler_output2"
for sub in ("plots", "data"):
    os.makedirs(os.path.join(out_dir, sub), exist_ok=True)

runtime_classic = {
    57:   11293.75,
    113:   6116.97,
    225:   3299.84,
    450:   1754.39,
    900:    951.39,
    1800:   523.96,
    3600:   244.36,
    7200:   142.32,
    14400:   57.28
}
runtime_strang = {
    57:   12266.13,
    113:   6585.70,
    225:   3178.31,
    450:   1619.90,
    900:    900.14,
    1800:   455.21,
    3600:   237.76,
    7200:   133.53,
    14400:   53.87
}

# ---------------------------------------------
# 2) Daten einlesen
# ---------------------------------------------

def load_species_over_time(root_folder):
    """
    Lädt alle Speziesverteilungen über alle Snapshots für alle dt_*-Ordner.

    Rückgabe:
    {
        dt_1: {
            "CO2@": [np.array, np.array, ...],  # für jeden Snapshot
            "Ca+2": [...],
            ...
        },
        ...
    }
    """
    result = {}

    for dt_folder in sorted(os.listdir(root_folder)):
        # Nur relevante dt-Ordner berücksichtigen
        if "dt_" not in dt_folder:
            continue

        # dt-Wert aus Ordnernamen extrahieren
        try:
            dt_str = dt_folder.split("_")[-1]
            dt_value = int(dt_str)
        except ValueError:
            print(f"Überspringe Ordner {dt_folder} - kein gültiger dt-Wert.")
            continue

        dt_path = os.path.join(root_folder, dt_folder)
        species_over_time = {}

        for sub in sorted(os.listdir(dt_path)):
            if not sub.startswith("snapshot_"):
                continue

            npz_path = os.path.join(dt_path, sub, "snapshot_data.npz")
            if not os.path.exists(npz_path):
                continue

            try:
                data = np.load(npz_path)
                for key in data.files:
                    if key in {"mesh", "porosity"}:
                        continue
                    if key not in species_over_time:
                        species_over_time[key] = []
                    species_over_time[key].append(data[key])
            except Exception as e:
                print(f"Fehler beim Laden von {npz_path}: {e}")

        if species_over_time:
            result[dt_value] = species_over_time

    return result


# Daten laden
species_classic = load_species_over_time("simulation_output_classic")
species_strang  = load_species_over_time("simulation_output_strang")


# ---------------------------------------------
# 3) Norm-Funktionen
# ---------------------------------------------

def get_temporal_norm(x, type_of_norm, temporal_axis, dt=None):
    """
    Berechnet die Norm über die Zeitachse.

    Eingabe:
        x : np.ndarray mit Shape [Anzahl Zeitpunkte, Anzahl Zellen]
        type_of_norm : "L_2" oder "L_inf"
        temporal_axis : Achse, über die die Zeit verläuft (typ. axis=0)
        dt : Zeitschrittweite in Sekunden (nur für L_2 erforderlich)

    Ausgabe:
        np.ndarray mit Länge = Anzahl Zellen (also 1 Wert pro Zelle)
    """
    if type_of_norm == "L_2":
        assert dt is not None
        return np.linalg.norm(x=x, ord=2, axis=temporal_axis) * np.sqrt(dt)
    elif type_of_norm == "L_inf":
        return np.linalg.norm(x=x, ord=np.inf, axis=temporal_axis)
    else:
        raise ValueError(f"Unsupported norm type: {type_of_norm}")


def get_spatial_norm(x, type_of_norm, spatial_axis, dx=None):
    """
    Berechnet die Norm über die Raumachse.

    Eingabe:
        x : np.ndarray mit Shape [Anzahl Zeitpunkte, Anzahl Zellen]
        type_of_norm : "L_2" oder "L_inf"
        spatial_axis : Achse, über die der Raum verläuft (typ. axis=1)
        dx : Zellbreite in Metern (nur für L_2 erforderlich)

    Ausgabe:
        np.ndarray mit Länge = Anzahl Zeitpunkte (also 1 Wert pro Snapshot)
    """
    if type_of_norm == "L_2":
        assert dx is not None
        return np.linalg.norm(x=x, ord=2, axis=spatial_axis) * np.sqrt(dx)
    elif type_of_norm == "L_inf":
        return np.linalg.norm(x=x, ord=np.inf, axis=spatial_axis)
    else:
        raise ValueError(f"Unsupported norm type: {type_of_norm}")


# ---------------------------------------------
# 4) Fehler berechnen
# ---------------------------------------------

# Konfiguration
dx = 0.01              
dt_days = 10            
dt_seconds = dt_days * 86400

# Ergebnisse pro dt und Spezies
error_results_s = {}
error_results_c = {}

# Gemeinsame dt-Werte identifizieren
common_dts = set(species_classic.keys()) & set(species_strang.keys())

for dt in sorted(common_dts):
    data_c = species_classic[dt]
    data_s = species_strang[dt]

    # Gemeinsame Spezies
    common_species = set(data_c.keys()) & set(data_s.keys())
    error_results_s[dt] = {}
    error_results_c[dt] = {}

    for species in sorted(common_species):
        # shape = [time, space]
        arr_c = np.array(data_c[species])  # classic
        arr_s = np.array(data_s[species])  # strang
        reference_dt = 57
        ref_arr_c = np.array(species_classic[reference_dt][species])
        ref_arr_s = np.array(species_strang[reference_dt][species])
        residuals_strang_reff = np.abs(ref_arr_s - arr_s)
        residuals_classic_reff = np.abs(ref_arr_c - arr_c)
        residuals_classic_strang = np.abs(arr_c - arr_s)

        # gemittelter Fehler aller Zellen zum jeweiligen Snapshot n -> gemittelter Fehler über die mittleren Snapshot Fehler  
        # Ausgab: Skalar als float der den gloablen quadratischen Mittelwert der Residuen über Raum und Zeit darstellt
        l2_l2_s   = get_temporal_norm(get_spatial_norm(residuals_strang_reff, "L_2", spatial_axis=1, dx=dx), "L_2", temporal_axis=0, dt=dt_seconds)
        l2_l2_c   = get_temporal_norm(get_spatial_norm(residuals_classic_reff, "L_2", spatial_axis=1, dx=dx), "L_2", temporal_axis=0, dt=dt_seconds)

        # gemittelter Fehler aller Zellen zum jeweiligen Snapshot n -> maximum der gemittelten Werte 
        # Ausgabe: Skalar asl float des Maximum über Zeit der mittleren quadratischen Raumfehler
        linf_l2_s = get_temporal_norm(get_spatial_norm(residuals_strang_reff, "L_2", spatial_axis=1, dx=dx), "L_inf", temporal_axis=0)
        linf_l2_c = get_temporal_norm(get_spatial_norm(residuals_classic_reff, "L_2", spatial_axis=1, dx=dx), "L_inf", temporal_axis=0)

        # maximum aller Zellen zum jeweiligen Snapshot n -> maximum dieser maxima der Snapshots 
        # Ausgabe: Skalar als float globales Maximum des Fehlers (max über Raum und Zeit)
        linf_linf_s = get_temporal_norm(get_spatial_norm(residuals_strang_reff, "L_inf", spatial_axis=1), "L_inf", temporal_axis=0)
        linf_linf_c = get_temporal_norm(get_spatial_norm(residuals_classic_reff, "L_inf", spatial_axis=1), "L_inf", temporal_axis=0)

        # maximum aller Zellen zum jeweiligen Snapshot n -> gemittelter Fehler über die maximalen Snapshot Fehler  
        # Ausgabe: Skalar als float Zeitlicher Mittelwert (L₂) der jeweils größten Fehler pro Zeitschritt
        l2_linf_s = get_temporal_norm(get_spatial_norm(residuals_strang_reff, "L_inf", spatial_axis=1), "L_2", temporal_axis=0, dt=dt_seconds)
        l2_linf_c = get_temporal_norm(get_spatial_norm(residuals_classic_reff, "L_inf", spatial_axis=1), "L_2", temporal_axis=0, dt=dt_seconds)

        error_results_s[dt][species] = {
            "L2_L2": l2_l2_s,
            "Linf_L2": linf_l2_s,
            "Linf_Linf": linf_linf_s,
            "L2_Linf": l2_linf_s
        }

        error_results_c[dt][species] = {
            "L2_L2": l2_l2_c,
            "Linf_L2": linf_l2_c,
            "Linf_Linf": linf_linf_c,
            "L2_Linf": l2_linf_c
        }

pprint.pprint(error_results_c)

# ---------------------------------------------
# 5) Convergence-Plots erstellen & speichern
# ---------------------------------------------

reference_dt    = 57
dts = sorted(dt for dt in error_results_c.keys() if dt != reference_dt)
species_list = ["CO2@", "OH-", "CO3-2", "Mg+2", "Ca+2", "HCO3-", "calcite", "dolomite"]
norm_types   = ["L2_L2", "Linf_L2", "Linf_Linf", "L2_Linf"]
dts_plot     = sorted(dt for dt in error_results_c.keys() if dt != reference_dt)
dt_range     = np.array(dts_plot)
ncols, nrows = 3, 2

for norm in norm_types:
    fig, axes = plt.subplots(nrows, ncols, figsize=(15, 8), sharex=True, sharey=True)
    axes = axes.flatten()

    for idx, (ax, sp) in enumerate(zip(axes, species_list)):
        errs_c = np.array([error_results_c[dt][sp][norm] for dt in dts_plot])
        errs_s = np.array([error_results_s[dt][sp][norm] for dt in dts_plot])

        # Daten zeichnen
        ax.loglog(dts_plot, errs_c, "o-", label="klassisch")
        ax.loglog(dts_plot, errs_s, "s--", label="strang")

        # Vergleichslinien
        C1 = errs_c[-1] / dts_plot[-1]
        C2 = errs_c[-1] / dts_plot[-1]**2
        ax.loglog(dt_range, C1 * dt_range,   "--", color="gray",  label="O(Δt)")
        ax.loglog(dt_range, C2 * dt_range**2,"--", color="black", label="O(Δt²)")

        # invertierte x-Achse
        ax.set_xscale("log")
        ax.set_xlim(dts_plot[-1], dts_plot[0])

        # Formatierung
        ax.grid(which="major", linestyle="--", linewidth=0.5)
        ax.set_title(sp)
        row, col = divmod(idx, ncols)
        if col == 0:
            ax.set_ylabel(f"{norm}\nrelativ zu Referenz")
        if row == nrows-1:
            ax.set_xlabel("Δt [s]")
        if idx == 0:
            ax.legend(fontsize="small", loc="lower left")

    fig.suptitle(f"Konvergenz ({norm})", fontsize=16)
    plt.tight_layout(rect=[0,0,1,0.96])

    # speichern
    fname = os.path.join(out_dir, "plots", f"convergence_{norm}.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)


# ---------------------------------------------
# Medianfehler über alle Spezies pro Norm plotten
# ---------------------------------------------

for norm in norm_types:
    med_err_c = []
    med_err_s = []
    for dt in dts_plot:
        err_vals_c = [error_results_c[dt][sp][norm] for sp in species_list if sp in error_results_c[dt]]
        err_vals_s = [error_results_s[dt][sp][norm] for sp in species_list if sp in error_results_s[dt]]
        med_err_c.append(np.median(err_vals_c))
        med_err_s.append(np.median(err_vals_s))

    fig, ax = plt.subplots(figsize=(8, 6))

    ax.loglog(dts_plot, med_err_c, "o-", label="klassisch")
    ax.loglog(dts_plot, med_err_s, "s--", label="strang")

    # Vergleichslinien
    C1 = med_err_c[-1] / dts_plot[-1]
    C2 = med_err_c[-1] / dts_plot[-1]**2
    ax.loglog(dt_range, C1 * dt_range, "--", color="gray",  label="O(Δt)")
    ax.loglog(dt_range, C2 * dt_range**2, "--", color="black", label="O(Δt²)")

    # Achsen, Titel, etc.
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlim(dts_plot[-1], dts_plot[0])  # Invertierte x-Achse
    ax.set_title(f"Median-Fehler über alle Spezies – {norm}")
    ax.set_xlabel("Δt [s]")
    ax.set_ylabel(f"Medianfehler ({norm})")
    ax.grid(which="major", linestyle="--", linewidth=0.5)
    ax.legend()

    # speichern
    fname = os.path.join(out_dir, "plots", f"median_convergence_{norm}.png")
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)


# --- Euklidische Aggregation über Spezies pro Norm plotten ---


for norm in norm_types:
    euclid_err_c = []
    euclid_err_s = []
    for dt in dts_plot:
        vals_c = [error_results_c[dt][sp][norm] for sp in species_list if sp in error_results_c[dt]]
        vals_s = [error_results_s[dt][sp][norm] for sp in species_list if sp in error_results_s[dt]]
        euclid_err_c.append(np.sqrt(np.sum(np.square(vals_c))))
        euclid_err_s.append(np.sqrt(np.sum(np.square(vals_s))))

    fig, ax = plt.subplots(figsize=(8, 6))
    ax.loglog(dts_plot, euclid_err_c, "o-", label="klassisch (euclid über Spezies)")
    ax.loglog(dts_plot, euclid_err_s, "s--", label="strang (euclid über Spezies)")

    # Vergleichslinien (aus klassisch skaliert, wie bei dir)
    C1 = euclid_err_c[-1] / dts_plot[-1]
    C2 = euclid_err_c[-1] / (dts_plot[-1]**2)
    dt_range = np.array(dts_plot)
    ax.loglog(dt_range, C1 * dt_range,   "--", color="gray",  label="O(Δt)")
    ax.loglog(dt_range, C2 * dt_range**2,"--", color="black", label="O(Δt²)")

    ax.set_xscale("log"); ax.set_yscale("log")
    ax.set_xlim(dts_plot[-1], dts_plot[0])
    ax.set_xlabel("Δt [s]")
    ax.set_ylabel(f"Gesamtfehler (euclid über Spezies) – {norm}")
    ax.set_title(f"Konvergenz (euclid über Spezies) – {norm}")
    ax.grid(which="major", linestyle="--", linewidth=0.5)
    ax.legend()

    fname = os.path.join(out_dir, "plots", f"convergence_{norm}_euclidSpecies.png")
    fig.tight_layout()
    fig.savefig(fname, dpi=300)
    plt.close(fig)



# ---------------------------------------------
# 6) Balkendiagramme erstellen & speichern
# ---------------------------------------------

selected_dts = [113, 450, 1800]
error_type   = "L2_L2"
species_bar  = ["CO2@", "OH-", "CO3-2", "Mg+2", "Ca+2", "HCO3-", "calcite", "dolomite"]
x            = np.arange(len(species_bar))
width        = 0.35

for dt in selected_dts:
    vals_c = [error_results_c[dt][sp][error_type] for sp in species_bar]
    vals_s = [error_results_s[dt][sp][error_type] for sp in species_bar]

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.bar(x - width/2, vals_c, width, label="klassisch")
    ax.bar(x + width/2, vals_s, width, label="strang")
    ax.set_xticks(x)
    ax.set_xticklabels(species_bar, rotation=90)
    ax.set_ylabel(f"{error_type} relativ zu Referenz")
    ax.set_title(f"Fehlervergleich pro Spezies bei Δt = {dt} s")
    ax.grid(axis="y", linestyle="--", linewidth=0.5)
    ax.legend()

    plt.tight_layout()
    # speichern
    fname = os.path.join(out_dir, "plots", f"bar_dt_{dt}.png")
    fig.savefig(fname, dpi=300)
    plt.close(fig)


# ---------------------------------------------
# 7) Export der Fehlerdaten
# ---------------------------------------------

rows = []
for schema, results in [("klassisch", error_results_c), ("strang", error_results_s)]:
    for dt, sp_dict in results.items():
        for sp, norm_dict in sp_dict.items():
            for norm, val in norm_dict.items():
                rows.append({
                    "schema": schema,
                    "dt":      dt,
                    "species": sp,
                    "norm":    norm,
                    "error":   float(val)
                })

df = pd.DataFrame(rows)
csv_path  = os.path.join(out_dir, "data", "errors_all.csv")
df.to_csv(csv_path, index=False)



def plot_spatial_error_with_gradient(
    species_data: dict[int, np.ndarray],
    reference_data: dict[int, np.ndarray],
    sp: str,
    dt: int,
    dx: float = 0.01,
    dt_days: float = 10.0,
    save_path: str | None = None,
):
    """
    Erstellt eine Plot-Matrix mit zwei Zeilen pro Snapshot:
    1. Gradient der Referenzlösung
    2. Absoluter Fehler |ref - sim|

    Spezies: `sp`, Zeitschritt: `dt`, Zeitskala: `dt_days`, Raumskala: `dx`.
    Optional: Speicherung als PNG unter `save_path`.
    """

    # --- Daten vorbereiten ---
    ref_arr = np.array(reference_data[sp])    # shape [snapshots, cells]
    sim_arr = np.array(species_data[sp])
    res = np.abs(ref_arr - sim_arr)
    n_snapshots = res.shape[0]
    x = np.arange(res.shape[1]) * dx

    # --- Globale Maxima für y-Achsen ---
    max_grad = max(np.abs(np.gradient(ref_arr[i], dx)).max() for i in range(n_snapshots))
    max_err = res.max()

    # --- Layout: 2 Zeilen pro Snapshot ---
    ncols = 3
    nrows = int(np.ceil(n_snapshots / ncols))
    fig, axes = plt.subplots(2 * nrows, ncols, figsize=(4 * ncols, 6 * nrows), sharex=True)

    # --- Plotten ---
    for idx in range(n_snapshots):
        row, col = divmod(idx, ncols)
        day = idx * dt_days

        # Gradient
        grad_ax = axes[2 * row][col]
        grad = np.gradient(ref_arr[idx], dx)
        grad_ax.plot(x, grad, label="∂c/∂x (Gradient)", color="tab:blue")
        grad_ax.set_ylim(-max_grad, max_grad)
        grad_ax.set_title(f"Tag {day:.0f} – Gradient")
        grad_ax.grid(True, linestyle="--", linewidth=0.5)
        if col == 0:
            grad_ax.set_ylabel("∂c/∂x")

        # Fehler
        err_ax = axes[2 * row + 1][col]
        err_ax.plot(x, res[idx], "-o", label="Fehler", color="tab:orange")
        err_ax.set_ylim(0, max_err)
        err_ax.set_title(f"Tag {day:.0f} – Fehler")
        err_ax.grid(True, linestyle="--", linewidth=0.5)
        if col == 0:
            err_ax.set_ylabel("Fehler")
        if row == nrows - 1:
            err_ax.set_xlabel("Position x [m]")

    # --- Layout finalisieren ---
    fig.suptitle(f"Gradient & Fehler – {sp}, Δt = {dt} s", fontsize=18)
    plt.tight_layout(rect=[0, 0, 1, 0.96])

    # --- Speichern oder Anzeigen ---
    if save_path:
        fig.savefig(save_path, dpi=300)
    else:
        plt.show()

    plt.close(fig)


plot_spatial_error_with_gradient(
    species_data   = species_strang[113],
    reference_data = species_strang[57],
    sp             = "dolomite",
    dt             = 113,
    dx             = 0.01,
    dt_days        = 10.0,
    save_path = os.path.join(out_dir, "plots", "spatial_error_gradient_dt113.png")
)

# Normen und Zeitschritte
NORM1 = "L2_L2"
NORM2 = "Linf_L2"
dts = sorted(runtime_classic)

# Fehler-Median-Listen initialisieren
med_err1_c = []
med_err1_s = []
med_err2_c = []
med_err2_s = []
euclid1_c, euclid1_s = [], []
euclid2_c, euclid2_s = [], []

# Medianfehler für beide Normen berechnen
for dt in dts:
    errs1_c = [error_results_c[dt][sp][NORM1] for sp in error_results_c[dt]]
    errs1_s = [error_results_s[dt][sp][NORM1] for sp in error_results_s[dt]]
    errs2_c = [error_results_c[dt][sp][NORM2] for sp in error_results_c[dt]]
    errs2_s = [error_results_s[dt][sp][NORM2] for sp in error_results_s[dt]]
    
    med_err1_c.append(np.median(errs1_c))
    med_err1_s.append(np.median(errs1_s))
    med_err2_c.append(np.median(errs2_c))
    med_err2_s.append(np.median(errs2_s))

    euclid1_c.append(np.sqrt(np.sum(np.square(errs1_c))))
    euclid1_s.append(np.sqrt(np.sum(np.square(errs1_s))))
    euclid2_c.append(np.sqrt(np.sum(np.square(errs2_c))))
    euclid2_s.append(np.sqrt(np.sum(np.square(errs2_s))))

# Speedup berechnen
speedup = [
    (runtime_classic[dt] - runtime_strang[dt]) / runtime_classic[dt] * 100
    for dt in dts
]

# Accuracy Gain absichern gegen Division durch 0
accuracy_gain1 = [
    ((med_err1_c[i] - med_err1_s[i]) / med_err1_c[i] * 100) if med_err1_c[i] != 0 and not np.isnan(med_err1_c[i]) else np.nan
    for i in range(len(dts))
]

accuracy_gain2 = [
    ((med_err2_c[i] - med_err2_s[i]) / med_err2_c[i] * 100) if med_err2_c[i] != 0 and not np.isnan(med_err2_c[i]) else np.nan
    for i in range(len(dts))
]

accuracy_gain1_euclid = [
    ((euclid1_c[i] - euclid1_s[i]) / euclid1_c[i] * 100) if euclid1_c[i] != 0 and not np.isnan(euclid1_c[i]) else np.nan
    for i in range(len(dts))
]
accuracy_gain2_euclid = [
    ((euclid2_c[i] - euclid2_s[i]) / euclid2_c[i] * 100) if euclid2_c[i] != 0 and not np.isnan(euclid2_c[i]) else np.nan
    for i in range(len(dts))
]

# Tabelle zusammenstellen
df = pd.DataFrame({
    "Δt [s]":                      dts,
    "Runtime Classic [s]":         [runtime_classic[dt] for dt in dts],
    "Runtime Strang [s]":          [runtime_strang[dt] for dt in dts],
    "Speedup (%)":                 speedup,
    f"Median {NORM1} Classic":     med_err1_c,
    f"Median {NORM1} Strang":      med_err1_s,
    f"Accuracy Gain {NORM1} (%)":  accuracy_gain1,
    f"Median {NORM2} Classic":     med_err2_c,
    f"Median {NORM2} Strang":      med_err2_s,
    f"Accuracy Gain {NORM2} (%)":  accuracy_gain2,
    f"Euclid {NORM1} Classic":     euclid1_c,
    f"Euclid {NORM1} Strang":      euclid1_s,
    f"Accuracy Gain {NORM1} Euclid (%)":  accuracy_gain1_euclid,
    f"Euclid {NORM2} Classic":     euclid2_c,
    f"Euclid {NORM2} Strang":      euclid2_s,
    f"Accuracy Gain {NORM2} Euclid (%)":  accuracy_gain2_euclid,
})

# Ausgabe und Export
print(df.to_string(index=False))
df.to_csv("fehler_output2/data/median_runtime_error_extended_3.csv", index=False)

