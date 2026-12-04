import pytest

from soberana_toolkit.geosenegal.legend import AQUIFER, OCCSOL, bilingual

OCCSOL_2015 = [
    "Carrière Infrastructure Mine", "Cours d'eau", "Culture pluviale", "Forêt", "Localité",
    "Mangrove", "Mare", "Plaine inondable", "Savane", "Sol nu", "Tanne", "Vasière",
]
OCCSOL_2020 = [
    "Carrière Mine Infrastructure", "Cours d'eau", "Culture pluviale", "Forêt", "Localité",
    "Mangrove", "Mare", "Plaine inondable", "Savane", "Sol nu", "Tanne", "Vasière",
]
NAPPES = [
    "Continental", "Eocene", "Infrabasalt", "Maastrichtien", "Oligo-miocène", "Paléocène",
    "Quaternaire", "Socle paléocène",
]


@pytest.mark.parametrize("term", OCCSOL_2015 + OCCSOL_2020)
def test_every_occsol_class_has_english(term):
    assert OCCSOL[term]


@pytest.mark.parametrize("term", NAPPES)
def test_every_aquifer_has_english(term):
    assert AQUIFER[term]


def test_bilingual_puts_english_in_parentheses():
    assert bilingual("Vasière", OCCSOL) == "Vasière (mudflat)"


def test_bilingual_rejects_untranslated_term():
    with pytest.raises(KeyError):
        bilingual("Inconnu", OCCSOL)
