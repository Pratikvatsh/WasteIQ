impact_data = {
    "plastic": {
        "recyclability": 60,
        "co2_landfill": 3.1,
        "impact": "High pollution, non-biodegradable",
        "suggestion": "Recycle in plastic bin"
    },
    "paper": {
        "recyclability": 85,
        "co2_landfill": 1.8,
        "impact": "Low impact, biodegradable",
        "suggestion": "Place in paper recycling bin"
    },
    "glass": {
        "recyclability": 95,
        "co2_landfill": 2.5,
        "impact": "Reusable but energy intensive",
        "suggestion": "Recycle in glass container"
    },
    "metal": {
        "recyclability": 90,
        "co2_landfill": 2.9,
        "impact": "Highly recyclable, valuable material",
        "suggestion": "Send for metal recycling"
    },
    "cardboard": {
        "recyclability": 88,
        "co2_landfill": 2.0,
        "impact": "Eco-friendly, biodegradable",
        "suggestion": "Flatten and recycle"
    },
    "trash": {
        "recyclability": 10,
        "co2_landfill": 4.2,
        "impact": "Severe environmental harm",
        "suggestion": "Dispose in general waste bin"
    }
}

def get_impact(waste_type):
    return impact_data.get(waste_type, None)