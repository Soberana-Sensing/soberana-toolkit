"""French legend terms from GeoSenegal layers, with the English alongside."""

OCCSOL = {
    "Savane": "savanna",
    "Forêt": "forest",
    "Culture pluviale": "rain-fed cropland",
    "Cours d'eau": "watercourse",
    "Mangrove": "mangrove",
    "Vasière": "mudflat",
    "Tanne": "salt flat",
    "Localité": "settlement",
    "Plaine inondable": "floodplain",
    "Sol nu": "bare soil",
    "Mare": "pond",
    "Carrière Infrastructure Mine": "quarry / mine infrastructure",
    "Carrière Mine Infrastructure": "quarry / mine infrastructure",
}

AQUIFER = {
    "Continental": "continental",
    "Quaternaire": "Quaternary",
    "Oligo-miocène": "Oligo-Miocene",
    "Eocene": "Eocene",
    "Paléocène": "Paleocene",
    "Socle paléocène": "Paleocene basement",
    "Maastrichtien": "Maastrichtian",
    "Infrabasalt": "infrabasalt",
}


def bilingual(term: str, table: dict[str, str]) -> str:
    """Return ``French (English)``. Raises KeyError for a term the table does not cover."""
    return f"{term} ({table[term]})"
