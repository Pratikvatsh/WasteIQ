"""Disposal guidance and rough environmental reference values for each waste class.

The Streamlit app (app.py) and the command-line tool (main.py) both read from this table,
so they always show the same figures. The numbers are approximate reference values for the
material, not measurements of the photographed object.
"""

from __future__ import annotations


IMPACT_DATA = {
    "cardboard": {
        "recyclability": 75, "co2": 1.1,
        "bin": "Dry recycling / cardboard collection",
        "desc": "Flatten clean cardboard before recycling. Wet or oily cardboard should stay out of the recycling stream.",
        "recommendation": "Flatten boxes, remove excess tape, and keep the material dry before collection.",
        "tip": "Pizza boxes can be recycled only when the greasy section is torn away.",
    },
    "glass": {
        "recyclability": 85, "co2": 0.9,
        "bin": "Glass bank or dry recycling",
        "desc": "Glass can be recycled repeatedly when sorted correctly and kept free from ceramic or mirror glass.",
        "recommendation": "Rinse bottles and jars, remove lids, and separate broken glass safely.",
        "tip": "Pyrex, mirrors, bulbs, and window glass need separate handling.",
    },
    "metal": {
        "recyclability": 90, "co2": 2.9,
        "bin": "Metal or mixed dry recycling",
        "desc": "Metal is highly recyclable and usually saves substantial energy compared with new production.",
        "recommendation": "Rinse cans, crush them if needed, and send larger pieces to scrap collection.",
        "tip": "Aluminium recycling can save about 95% of the energy used for primary production.",
    },
    "paper": {
        "recyclability": 70, "co2": 1.3,
        "bin": "Paper recycling",
        "desc": "Clean, dry paper is recyclable, but food grease and wax coatings reduce recovery quality.",
        "recommendation": "Keep paper dry and separate glossy, waxed, or food-soiled paper when required locally.",
        "tip": "Shredded paper is easier to recover when bagged rather than loose.",
    },
    "plastic": {
        "recyclability": 30, "co2": 6.0,
        "bin": "Plastic or mixed dry recycling",
        "desc": "Plastic varies widely by resin type. PET and HDPE containers are the easiest to recycle.",
        "recommendation": "Rinse containers, check the resin code, and avoid recycling greasy or multilayer plastic.",
        "tip": "Types 1 and 2 are commonly accepted; films and packets often need special collection.",
    },
    "trash": {
        "recyclability": 5, "co2": 8.5,
        "bin": "General waste",
        "desc": "Residual waste usually goes to landfill or incineration, so reduction and separation matter most.",
        "recommendation": "Before disposal, separate any recyclable, reusable, or compostable parts.",
        "tip": "A quick second sort can divert a surprising amount from the black bin.",
    },
}


def get_impact(waste_type: str) -> dict | None:
    """Return the guidance for a predicted class, or None for an unknown label."""
    return IMPACT_DATA.get(waste_type)
