# HOTOSM · EDA del 24 nov (scripts y resultados)

Descomprimir en la carpeta del proyecto:

```bash
cd ~/proyectos/hotosm-road-extraction
unzip ~/Descargas/hotosm_eda_24nov.zip
```

Crea `scripts/` y `data/derived/`. `data/` no se sube a git: son datos derivados del challenge.

## Scripts (`scripts/`)

| Script | Qué hace |
| --- | --- |
| `eda_csv.py` | EDA de Train.csv y Test.csv: escala, teselas vacías, longitudes, vértices y topología por tesela. |
| `adjacency.py` | Reconstruye qué teselas de train son vecinas emparejando las carreteras que cruzan el borde común. Genera `train_mosaic.csv`. |
| `e01_round_trip.py` | E01: pasa las etiquetas reales por la vectorización del starter y mide la F1 y el desplazamiento. |
| `overlay_labels.py` | Dibuja las etiquetas y la franja de ±1 m sobre 12 imágenes por ciudad, leyendo directo del zip del challenge (S7). |

Cómo correrlos:

```bash
python3 scripts/overlay_labels.py --zip ~/Descargas/"HOTOSM_Train(2).zip" --out outputs/overlays
python3 scripts/eda_csv.py --train data/zindi/Train.csv --test data/zindi/Test.csv --sample data/zindi/SampleSubmission.csv --out data/derived
python3 scripts/adjacency.py --train data/zindi/Train.csv --test data/zindi/Test.csv --out data/derived
python3 scripts/e01_round_trip.py --train data/zindi/Train.csv --out data/derived
```

Requisitos: `pip install numpy scipy pillow shapely` (shapely 2).

## Resultados (`data/derived/`)

| Archivo | Contenido |
| --- | --- |
| `train_tile_stats.csv` | Una fila por tesela de train: vacía o no, partes, vértices, longitud (px y m), cobertura del buffer de 1 m, intersecciones, callejones y componentes. |
| `train_mosaic.csv` | Una fila por tesela de train: ciudad (inferida de la escala), mpp, mosaico, columna y fila relativas, tamaño del mosaico. Sin mosaico = no se pudo colocar. Base de la propuesta de D2. |
| `eda_summary.json`, `adjacency_summary.json` | Resúmenes numéricos de la EDA y de la reconstrucción de vecindad. |
| `e01_summary.json`, `e01_per_tile.csv` | E01 por variante, ciudad y tesela. |
