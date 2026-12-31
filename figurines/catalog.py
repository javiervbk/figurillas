"""Fields of the institutional catalog used in E4. No other module reads the catalog."""
import re
import unicodedata

import pandas as pd

from .config import CATALOG
from .inventory import digits

CULTURE_PLACE = ["Cultura", "Procedencia"]
FIELDS = ["Nombre_o_tema", "Cultura", "Procedencia", "Materia_prima"]
# Style -> fields in which it is looked for, and regular expression over the normalized text.
STYLES = {
    "smiling_faces": (["Nombre_o_tema"], r"SONRIENTE"), "remojadas": (["Cultura"], r"REMOJADAS"),
    "chupicuaro": (CULTURE_PLACE, r"CHUPICUARO"), "colima": (CULTURE_PLACE, r"\bCOLIMA\b"), "jaina": (CULTURE_PLACE, r"\bJAINA\b"),
    "teotihuacan": (CULTURE_PLACE, r"TEOTIHUACAN"), "tlatilco": (CULTURE_PLACE, r"TLATILCO"),
    "xochitecatl": (CULTURE_PLACE, r"XOCHITECATL"), "mezcala": (CULTURE_PLACE, r"\bMEZCALA\b")}
# Macro-traditions, looked for in culture and provenance: second level of relevance of Section V-D.
TRADITIONS = {
    "west_mexico": r"OCCIDENTE|TUMBAS DE TIRO|COLIMA|JALISCO|NAYARIT|CHUPICUARO|MICHOACAN|TARASC|PURE",
    "gulf_coast": r"REMOJADAS|VERACRUZ|TOTONACA|HUASTEC|GOLFO", "maya": r"\bMAYA\b|JAINA|CAMPECHE|YUCATAN|CHIAPAS|PETEN",
    "central_highlands": r"TEOTIHUACAN|MEXICA|AZTECA|ALTIPLANO|TLATILCO|CUICUILCO|TOLTECA|XOCHI", "guerrero": r"MEZCALA|GUERRERO",
    "oaxaca": r"ZAPOTEC|MIXTEC|OAXACA|MONTE ALBAN"}


def normalize(text):
    """Upper case, without accents or repeated spaces."""
    if pd.isna(text):
        return ""
    return re.sub(r"\s+", " ", unicodedata.normalize("NFKD", str(text)).encode("ascii", "ignore").decode().upper().strip())


def read_catalog():
    """Normalized fields, indexed by the digits of the inventory number (first record of each)."""
    catalog = pd.read_excel(CATALOG, header=1)
    catalog.columns = [str(c).strip() for c in catalog.columns]
    catalog["record"] = catalog.Numero_de_inventario.map(digits)
    return catalog.dropna(subset=["record"]).drop_duplicates("record").set_index("record")[FIELDS].map(normalize)


def codes(records):
    """Membership of each record in the styles and traditions, and which fields are filled in."""
    out = pd.DataFrame(dict(material=records.Materia_prima.replace("", None)))
    for column, field in (("name", "Nombre_o_tema"), ("culture", "Cultura"), ("provenance", "Procedencia")):
        out[f"{column}_recorded"] = (records[field] != "").astype(int)
    for style, (fields, pattern) in STYLES.items():
        out[f"style_{style}"] = records[fields].apply(lambda column: column.str.contains(pattern, regex=True)).any(axis=1).astype(int)
    for tradition, pattern in TRADITIONS.items():
        out[f"tradition_{tradition}"] = (records.Cultura + " | " + records.Procedencia).str.contains(pattern, regex=True).astype(int)
    return out
