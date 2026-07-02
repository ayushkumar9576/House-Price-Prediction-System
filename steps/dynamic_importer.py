"""
PURPOSE:
    Creates a small sample DataFrame (2 rows) with realistic property features
    and returns it as a JSON string. This simulates loading batch data from an
    external source (API, database, file) for the inference pipeline.
"""

import logging
import pandas as pd
from zenml import step

logger = logging.getLogger(__name__)

@step
def dynamic_importer()-> str:
    logger.info("Dynamically importing data to test the model")

    data = {
        "Order": [1, 2],
        "PID": [526301100, 526301101],
        "MS SubClass": [60, 20],
        "Lot Frontage": [65.0, 80.0],
        "Lot Area": [8450, 9600],
        "Overall Qual": [7, 6],
        "Overall Cond": [5, 8],
        "Year Built": [2003, 1976],
        "Year Remod/Add": [2003, 1976],
        "Mas Vnr Area": [196.0, 0.0],
        "BsmtFin SF 1": [706, 978],
        "BsmtFin SF 2": [0, 0],
        "Bsmt Unf SF": [150, 284],
        "Total Bsmt SF": [856, 1262],
        "1st Flr SF": [856, 1262],
        "2nd Flr SF": [854, 0],
        "Low Qual Fin SF": [0, 0],
        "Gr Liv Area": [1710, 1262],
        "Bsmt Full Bath": [1, 0],
        "Bsmt Half Bath": [0, 1],
        "Full Bath": [2, 2],
        "Half Bath": [1, 0],
        "Bedroom AbvGr": [3, 3],
        "Kitchen AbvGr": [1, 1],
        "TotRms AbvGrd": [8, 6],
        "Fireplaces": [0, 1],
        "Garage Yr Blt": [2003.0, 1976.0],
        "Garage Cars": [2, 2],
        "Garage Area": [548, 460],
        "Wood Deck SF": [0, 298],
        "Open Porch SF": [61, 0],
        "Enclosed Porch": [0, 0],
        "3Ssn Porch": [0, 0],
        "Screen Porch": [0, 0],
        "Pool Area": [0, 0],
        "Misc Val": [0, 0],
        "Mo Sold": [2, 5],
        "Yr Sold": [2008, 2007],
        "MS Zoning": ["RL", "RL"],
        "Street": ["Pave", "Pave"],
        "Alley": ["NA", "NA"],
        "Lot Shape": ["Reg", "Reg"],
        "Land Contour": ["Lvl", "Lvl"],
        "Utilities": ["AllPub", "AllPub"],
        "Lot Config": ["Inside", "FR2"],
        "Land Slope": ["Gtl", "Gtl"],
        "Neighborhood": ["CollgCr", "Veenker"],
        "Condition 1": ["Norm", "Feedr"],
        "Condition 2": ["Norm", "Norm"],
        "Bldg Type": ["1Fam", "1Fam"],
        "House Style": ["2Story", "1Story"],
        "Roof Style": ["Gable", "Gable"],
        "Roof Matl": ["CompShg", "CompShg"],
        "Exterior 1st": ["VinylSd", "MetalSd"],
        "Exterior 2nd": ["VinylSd", "MetalSd"],
        "Mas Vnr Type": ["BrkFace", "None"],
        "Exter Qual": ["Gd", "TA"],
        "Exter Cond": ["TA", "TA"],
        "Foundation": ["PConc", "CBlock"],
        "Bsmt Qual": ["Gd", "Gd"],
        "Bsmt Cond": ["TA", "TA"],
        "Bsmt Exposure": ["No", "Gd"],
        "BsmtFin Type 1": ["GLQ", "ALQ"],
        "BsmtFin Type 2": ["Unf", "Unf"],
        "Heating": ["GasA", "GasA"],
        "Heating QC": ["Ex", "Ex"],
        "Central Air": ["Y", "Y"],
        "Electrical": ["SBrkr", "SBrkr"],
        "Kitchen Qual": ["Gd", "TA"],
        "Functional": ["Typ", "Typ"],
        "Fireplace Qu": ["NA", "TA"],
        "Garage Type": ["Attchd", "Attchd"],
        "Garage Finish": ["RFn", "RFn"],
        "Garage Qual": ["TA", "TA"],
        "Garage Cond": ["TA", "TA"],
        "Paved Drive": ["Y", "Y"],
        "Pool QC": ["NA", "NA"],
        "Fence": ["NA", "MnPrv"],
        "Misc Feature": ["NA", "NA"],
        "Sale Type": ["WD", "WD"],
        "Sale Condition": ["Normal", "Normal"],
    }

    df = pd.DataFrame(data)
    json_data = df.to_json(orient="split")
    return json_data
