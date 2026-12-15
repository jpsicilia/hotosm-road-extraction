"""Project-wide constants. See docs/EXPERIMENTS.md for the decisions (D2, D5, D6) behind each value."""

TILE_SIZE = 256  # D5: train and predict at full resolution
BAND_WIDTH_PX = 5.0  # width of the training band drawn around each centreline
BUFFER_METRES = 1.0  # challenge metric: buffered centreline F1 at 1 m

# metres_per_pixel (4 decimals, as a string) -> city. Strong inference, see docs/EXPERIMENTS.md "Data facts".
CITY_BY_MPP = {
    "0.2953": "Freetown",
    "0.2954": "Freetown",
    "0.2985": "Nairobi",
    "0.2477": "Stellenbosch",
    "0.2478": "Stellenbosch",
}
CITIES = ("Freetown", "Nairobi", "Stellenbosch")

# D6: per-tile sampling weights by city.
CITY_SAMPLING_WEIGHT = {"Freetown": 0.95, "Nairobi": 2.3, "Stellenbosch": 2.4}

# D2: share of each city in the test set, used to weight the reported CV total.
TEST_CITY_MIX = {"Freetown": 0.920, "Nairobi": 0.045, "Stellenbosch": 0.035}

EMPTY_WKT = "MULTILINESTRING EMPTY"
SEED = 42


def mpp_key(mpp) -> str:
    """Normalise a metres_per_pixel value (str or float) to the 4-decimal key used in CITY_BY_MPP."""
    return f"{float(mpp):.4f}"


def city_of(mpp) -> str:
    return CITY_BY_MPP[mpp_key(mpp)]
