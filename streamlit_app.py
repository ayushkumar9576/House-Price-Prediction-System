"""
streamlit_app.py
----------------
Interactive house price prediction UI.

Run with:
    streamlit run streamlit_app.py

Supports two prediction modes (selectable in the sidebar):
  • ZenML MCP  — loads the sklearn pipeline directly (no server needed)
  • HTTP       — POSTs to a running `mlflow models serve` process
"""

import json
import logging

import numpy as np
import pandas as pd
import requests
import streamlit as st

st.set_page_config(
    page_title="House Price Predictor",
    layout="wide",
    initial_sidebar_state="expanded",
    menu_items={
        "Get Help": None,
        "Report a bug": None,
        "About": None,
    },
)

st.markdown(
    """
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600&display=swap');

    html, body, [class*="css"] { font-family: 'Inter', sans-serif; }

    /* ── Sidebar ── */
    [data-testid="stSidebar"] {
        border-right: 1px solid #d8d8d8;
    }

    /* ── Tabs ── */
    .stTabs [data-baseweb="tab-list"] {
        background: #e8e8e8;
        border-radius: 6px;
        padding: 3px;
        gap: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        border-radius: 5px;
        font-weight: 500;
        padding: 7px 16px;
        font-size: 0.88rem;
    }
    .stTabs [aria-selected="true"] {
        background: #ffffff !important;
    }

    /* ── Input fields — more visible in light mode ── */
    input[type="number"],
    input[type="text"],
    textarea,
    div[data-baseweb="input"] input,
    div[data-baseweb="select"] > div {
        background-color: #ffffff !important;
        border: 1px solid #b8b8b8 !important;
        border-radius: 5px !important;
    }
    div[data-baseweb="select"] > div:first-child {
        background-color: #ffffff !important;
        border: 1px solid #b8b8b8 !important;
    }

    /* ── Section headers ── */
    .section-header {
        font-size: 0.7rem;
        font-weight: 600;
        letter-spacing: 0.08em;
        text-transform: uppercase;
        color: #888;
        margin: 16px 0 6px 0;
        border-bottom: 1px solid #e0e0e0;
        padding-bottom: 4px;
    }

    /* ── Result card ── */
    .result-card {
        background: #ffffff;
        border: 1px solid #d8d8d8;
        border-radius: 8px;
        padding: 32px;
        text-align: center;
        margin: 20px 0;
    }
    .result-label {
        font-size: 0.78rem;
        font-weight: 600;
        letter-spacing: 0.1em;
        text-transform: uppercase;
        color: #888;
        margin-bottom: 10px;
    }
    .result-price {
        font-size: 2.8rem;
        font-weight: 600;
        color: #1a1a1a;
        line-height: 1.1;
    }
    .result-note {
        font-size: 0.78rem;
        color: #aaa;
        margin-top: 10px;
    }

    /* ── Info box ── */
    .info-box {
        background: #f0f0f0;
        border: 1px solid #d8d8d8;
        border-radius: 6px;
        padding: 12px 16px;
        font-size: 0.85rem;
        color: #555;
        margin-bottom: 10px;
    }

    /* ── Predict button ── */
    .stButton > button {
        background-color: #333333 !important;
        color: #ffffff !important;
        border: none !important;
        border-radius: 6px !important;
        font-weight: 500 !important;
        font-size: 0.95rem !important;
        padding: 12px 0 !important;
        width: 100% !important;
    }
    .stButton > button:hover {
        background-color: #444444 !important;
    }

    h1 { font-size: 1.5rem !important; font-weight: 600 !important; }
    </style>
    """,
    unsafe_allow_html=True,
)



logger = logging.getLogger(__name__)

OPTS = {
    "MS Zoning":       ["RL", "RM", "C (all)", "FV", "RH"],
    "Street":          ["Pave", "Grvl"],
    "Alley":           ["NA", "Pave", "Grvl"],
    "Lot Shape":       ["Reg", "IR1", "IR2", "IR3"],
    "Land Contour":    ["Lvl", "Bnk", "HLS", "Low"],
    "Utilities":       ["AllPub", "NoSewr", "NoSeWa", "ELO"],
    "Lot Config":      ["Inside", "Corner", "CulDSac", "FR2", "FR3"],
    "Land Slope":      ["Gtl", "Mod", "Sev"],
    "Neighborhood":    ["CollgCr","Veenker","Crawfor","NoRidge","Mitchel","Somerst",
                        "NWAmes","OldTown","BrkSide","Sawyer","NridgHt","NAmes",
                        "SawyerW","IDOTRR","MeadowV","Edwards","Timber","Gilbert",
                        "StoneBr","ClearCr","NPkVill","Blmngtn","BrDale","SWISU","Blueste"],
    "Condition 1":     ["Norm","Feedr","PosN","Artery","RRAe","RRNn","RRAn","PosA","RRNe"],
    "Condition 2":     ["Norm","Feedr","Artery","RRNn","PosN","PosA","RRAn","RRAe"],
    "Bldg Type":       ["1Fam","2fmCon","Duplex","TwnhsE","Twnhs"],
    "House Style":     ["2Story","1Story","1.5Fin","1.5Unf","SFoyer","SLvl","2.5Unf","2.5Fin"],
    "Roof Style":      ["Gable","Hip","Gambrel","Mansard","Flat","Shed"],
    "Roof Matl":       ["CompShg","WdShngl","Metal","WdShake","Membran","Tar&Grv","Roll","ClyTile"],
    "Exterior 1st":    ["VinylSd","MetalSd","Wd Sdng","HdBoard","BrkFace","WdShing",
                        "CemntBd","Plywood","AsbShng","Stucco","BrkComm","CBlock","Stone","ImStucc","AsphShn"],
    "Exterior 2nd":    ["VinylSd","MetalSd","Wd Shng","HdBoard","Plywood","Wd Sdng",
                        "CmentBd","BrkFace","Stucco","AsbShng","Brk Cmn","ImStucc","AsphShn","Stone","Other","CBlock"],
    "Mas Vnr Type":    ["BrkFace","None","Stone","BrkCmn","CBlock"],
    "Exter Qual":      ["Gd","TA","Ex","Fa"],
    "Exter Cond":      ["TA","Gd","Fa","Po","Ex"],
    "Foundation":      ["PConc","CBlock","BrkTil","Wood","Slab","Stone"],
    "Bsmt Qual":       ["Gd","TA","Ex","NA","Fa"],
    "Bsmt Cond":       ["TA","Gd","NA","Fa","Po"],
    "Bsmt Exposure":   ["No","Gd","Mn","Av","NA"],
    "BsmtFin Type 1":  ["GLQ","ALQ","Unf","Rec","BLQ","NA","LwQ"],
    "BsmtFin Type 2":  ["Unf","BLQ","NA","ALQ","Rec","LwQ","GLQ"],
    "Heating":         ["GasA","GasW","Grav","Wall","OthW","Floor"],
    "Heating QC":      ["Ex","Gd","TA","Fa","Po"],
    "Central Air":     ["Y","N"],
    "Electrical":      ["SBrkr","FuseF","FuseA","FuseP","Mix"],
    "Kitchen Qual":    ["Gd","TA","Ex","Fa"],
    "Functional":      ["Typ","Min1","Maj1","Min2","Mod","Maj2","Sev"],
    "Fireplace Qu":    ["NA","TA","Gd","Fa","Ex","Po"],
    "Garage Type":     ["Attchd","Detchd","BuiltIn","CarPort","NA","Basment","2Types"],
    "Garage Finish":   ["RFn","Unf","Fin","NA"],
    "Garage Qual":     ["TA","Fa","Gd","NA","Ex","Po"],
    "Garage Cond":     ["TA","Fa","NA","Gd","Po","Ex"],
    "Paved Drive":     ["Y","N","P"],
    "Pool QC":         ["NA","Ex","Fa","Gd"],
    "Fence":           ["NA","MnPrv","GdWo","GdPrv","MnWw"],
    "Misc Feature":    ["NA","Shed","Gar2","Othr","TenC"],
    "Sale Type":       ["WD","New","COD","ConLD","ConLI","CWD","ConLw","Con","Oth"],
    "Sale Condition":  ["Normal","Abnorml","Partial","AdjLand","Alloca","Family"],
}

DEFAULTS = {
    "Order": 1, "PID": 526301100, "MS SubClass": 60,
    "Lot Frontage": 65.0, "Lot Area": 8450,
    "Overall Qual": 7, "Overall Cond": 5,
    "Year Built": 2003, "Year Remod/Add": 2003,
    "Mas Vnr Area": 196.0,
    "BsmtFin SF 1": 706.0, "BsmtFin SF 2": 0.0,
    "Bsmt Unf SF": 150.0, "Total Bsmt SF": 856.0,
    "1st Flr SF": 856, "2nd Flr SF": 854,
    "Low Qual Fin SF": 0, "Gr Liv Area": 1710.0,
    "Bsmt Full Bath": 1, "Bsmt Half Bath": 0,
    "Full Bath": 2, "Half Bath": 1,
    "Bedroom AbvGr": 3, "Kitchen AbvGr": 1,
    "TotRms AbvGrd": 8, "Fireplaces": 0,
    "Garage Yr Blt": 2003.0, "Garage Cars": 2, "Garage Area": 548.0,
    "Wood Deck SF": 0.0, "Open Porch SF": 61,
    "Enclosed Porch": 0, "3Ssn Porch": 0, "Screen Porch": 0,
    "Pool Area": 0, "Misc Val": 0,
    "Mo Sold": 2, "Yr Sold": 2008,
}



def predict_zenml(df: pd.DataFrame, model_version: str) -> float:
    from zenml import Model
    mcp_model = Model(name="price_predictor", version=model_version)
    pipeline = mcp_model.load_artifact("sklearn_pipeline")
    log_pred = pipeline.predict(df)
    return float(np.exp(log_pred[0]))


def predict_http(df: pd.DataFrame, url: str) -> float:
    payload = {
        "dataframe_split": {
            "columns": df.columns.tolist(),
            "data":    df.values.tolist(),
        }
    }
    resp = requests.post(
        url,
        headers={"Content-Type": "application/json"},
        data=json.dumps(payload),
        timeout=15,
    )
    resp.raise_for_status()
    log_preds = resp.json().get("predictions", resp.json())
    return float(np.exp(np.array(log_preds)[0]))



with st.sidebar:
    st.markdown("## House Price Predictor")
    st.markdown("---")

    st.markdown("### Model Settings")
    mode = st.radio(
        "Prediction mode",
        ["ZenML MCP (direct)", "MLflow HTTP server"],
        help="ZenML MCP loads the model directly — no server needed.\nHTTP requires `mlflow models serve` running.",
    )

    if mode == "ZenML MCP (direct)":
        model_version = "latest"
        st.markdown(
            '<div class="info-box">No server needed. Make sure you\'ve run <code>python run_deployment.py</code> first.</div>',
            unsafe_allow_html=True,
        )
    else:
        server_url = st.text_input(
            "Server URL",
            value="http://127.0.0.1:5001/invocations",
        )
        st.markdown(
            '<div class="info-box">Start server first:<br><code>$env:MLFLOW_TRACKING_URI="..."</code><br><code>mlflow models serve -m models:/price_predictor/latest -p 5001 --env-manager=local</code></div>',
            unsafe_allow_html=True,
        )

    st.markdown("---")
    st.markdown(
        "Built with [ZenML](https://zenml.io) · [MLflow](https://mlflow.org) · [Streamlit](https://streamlit.io)",
        unsafe_allow_html=True,
    )



st.markdown("# House Price Prediction")
st.markdown("Fill in the property details below and click **Predict Price** to get an estimate.")
st.markdown("---")

tab1, tab2, tab3, tab4, tab5 = st.tabs([
    "Basic & Location",
    "Size & Area",
    "Quality & Features",
    "Garage & Outdoor",
    "Sale Info & Extras",
])

inputs: dict = {}

with tab1:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="section-header">Property ID</div>', unsafe_allow_html=True)
        inputs["Order"]       = st.number_input("Order",       value=DEFAULTS["Order"],       step=1)
        inputs["PID"]         = st.number_input("PID",         value=DEFAULTS["PID"],         step=1)
        inputs["MS SubClass"] = st.number_input("MS SubClass", value=DEFAULTS["MS SubClass"], step=1)
    with c2:
        st.markdown('<div class="section-header">Lot</div>', unsafe_allow_html=True)
        inputs["Lot Frontage"] = st.number_input("Lot Frontage (ft)", value=DEFAULTS["Lot Frontage"], step=1.0)
        inputs["Lot Area"]     = st.number_input("Lot Area (sqft)",   value=float(DEFAULTS["Lot Area"]), step=100.0)
        inputs["Lot Shape"]    = st.selectbox("Lot Shape",    OPTS["Lot Shape"])
        inputs["Lot Config"]   = st.selectbox("Lot Config",   OPTS["Lot Config"])
    with c3:
        st.markdown('<div class="section-header">Location</div>', unsafe_allow_html=True)
        inputs["MS Zoning"]    = st.selectbox("MS Zoning",    OPTS["MS Zoning"])
        inputs["Neighborhood"] = st.selectbox("Neighborhood", OPTS["Neighborhood"])
        inputs["Condition 1"]  = st.selectbox("Condition 1",  OPTS["Condition 1"])
        inputs["Condition 2"]  = st.selectbox("Condition 2",  OPTS["Condition 2"])

    c4, c5 = st.columns(2)
    with c4:
        st.markdown('<div class="section-header">Site</div>', unsafe_allow_html=True)
        inputs["Street"]       = st.selectbox("Street",        OPTS["Street"])
        inputs["Alley"]        = st.selectbox("Alley",         OPTS["Alley"])
        inputs["Land Contour"] = st.selectbox("Land Contour",  OPTS["Land Contour"])
        inputs["Land Slope"]   = st.selectbox("Land Slope",    OPTS["Land Slope"])
        inputs["Utilities"]    = st.selectbox("Utilities",     OPTS["Utilities"])
    with c5:
        st.markdown('<div class="section-header">Building Type</div>', unsafe_allow_html=True)
        inputs["Bldg Type"]   = st.selectbox("Building Type", OPTS["Bldg Type"])
        inputs["House Style"] = st.selectbox("House Style",   OPTS["House Style"])
        inputs["Year Built"]       = st.number_input("Year Built",       value=DEFAULTS["Year Built"],       step=1)
        inputs["Year Remod/Add"]   = st.number_input("Year Remodelled",  value=DEFAULTS["Year Remod/Add"],   step=1)

with tab2:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Floor Area (sqft)</div>', unsafe_allow_html=True)
        inputs["1st Flr SF"]      = st.number_input("1st Floor SF",      value=float(DEFAULTS["1st Flr SF"]),     step=10.0)
        inputs["2nd Flr SF"]      = st.number_input("2nd Floor SF",      value=float(DEFAULTS["2nd Flr SF"]),     step=10.0)
        inputs["Low Qual Fin SF"] = st.number_input("Low Quality Fin SF",value=float(DEFAULTS["Low Qual Fin SF"]),step=10.0)
        inputs["Gr Liv Area"]     = st.number_input("Above-Ground Living Area SF", value=DEFAULTS["Gr Liv Area"], step=10.0)
    with c2:
        st.markdown('<div class="section-header">Basement (sqft)</div>', unsafe_allow_html=True)
        inputs["Total Bsmt SF"]  = st.number_input("Total Basement SF",  value=DEFAULTS["Total Bsmt SF"],  step=10.0)
        inputs["BsmtFin SF 1"]   = st.number_input("Finished Bsmt SF 1", value=DEFAULTS["BsmtFin SF 1"],   step=10.0)
        inputs["BsmtFin SF 2"]   = st.number_input("Finished Bsmt SF 2", value=DEFAULTS["BsmtFin SF 2"],   step=10.0)
        inputs["Bsmt Unf SF"]    = st.number_input("Unfinished Bsmt SF", value=DEFAULTS["Bsmt Unf SF"],    step=10.0)

    st.markdown('<div class="section-header">Masonry</div>', unsafe_allow_html=True)
    c3, c4 = st.columns(2)
    with c3:
        inputs["Mas Vnr Type"] = st.selectbox("Masonry Veneer Type", OPTS["Mas Vnr Type"])
    with c4:
        inputs["Mas Vnr Area"] = st.number_input("Masonry Veneer Area (sqft)", value=DEFAULTS["Mas Vnr Area"], step=1.0)

with tab3:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="section-header">Overall</div>', unsafe_allow_html=True)
        inputs["Overall Qual"] = st.slider("Overall Quality",   1, 10, DEFAULTS["Overall Qual"])
        inputs["Overall Cond"] = st.slider("Overall Condition", 1, 10, DEFAULTS["Overall Cond"])
        inputs["Exter Qual"]   = st.selectbox("Exterior Quality",   OPTS["Exter Qual"])
        inputs["Exter Cond"]   = st.selectbox("Exterior Condition", OPTS["Exter Cond"])
    with c2:
        st.markdown('<div class="section-header">Rooms & Baths</div>', unsafe_allow_html=True)
        inputs["Full Bath"]      = st.number_input("Full Baths",          value=DEFAULTS["Full Bath"],      step=1)
        inputs["Half Bath"]      = st.number_input("Half Baths",          value=DEFAULTS["Half Bath"],      step=1)
        inputs["Bsmt Full Bath"] = st.number_input("Basement Full Baths", value=DEFAULTS["Bsmt Full Bath"], step=1)
        inputs["Bsmt Half Bath"] = st.number_input("Basement Half Baths", value=DEFAULTS["Bsmt Half Bath"], step=1)
        inputs["Bedroom AbvGr"]  = st.number_input("Bedrooms Above Grade",value=DEFAULTS["Bedroom AbvGr"],  step=1)
        inputs["Kitchen AbvGr"]  = st.number_input("Kitchens Above Grade",value=DEFAULTS["Kitchen AbvGr"],  step=1)
        inputs["TotRms AbvGrd"]  = st.number_input("Total Rooms Above Grade", value=DEFAULTS["TotRms AbvGrd"], step=1)
    with c3:
        st.markdown('<div class="section-header">Interior</div>', unsafe_allow_html=True)
        inputs["Kitchen Qual"] = st.selectbox("Kitchen Quality",  OPTS["Kitchen Qual"])
        inputs["Functional"]   = st.selectbox("Functionality",    OPTS["Functional"])
        inputs["Fireplaces"]   = st.number_input("Fireplaces",    value=DEFAULTS["Fireplaces"], step=1)
        inputs["Fireplace Qu"] = st.selectbox("Fireplace Quality",OPTS["Fireplace Qu"])
        inputs["Central Air"]  = st.selectbox("Central Air",      OPTS["Central Air"])
        inputs["Electrical"]   = st.selectbox("Electrical",       OPTS["Electrical"])
        inputs["Heating"]      = st.selectbox("Heating",          OPTS["Heating"])
        inputs["Heating QC"]   = st.selectbox("Heating QC",       OPTS["Heating QC"])

    c4, c5 = st.columns(2)
    with c4:
        st.markdown('<div class="section-header">Exterior</div>', unsafe_allow_html=True)
        inputs["Roof Style"]    = st.selectbox("Roof Style",     OPTS["Roof Style"])
        inputs["Roof Matl"]     = st.selectbox("Roof Material",  OPTS["Roof Matl"])
        inputs["Exterior 1st"]  = st.selectbox("Exterior 1st",   OPTS["Exterior 1st"])
        inputs["Exterior 2nd"]  = st.selectbox("Exterior 2nd",   OPTS["Exterior 2nd"])
        inputs["Foundation"]    = st.selectbox("Foundation",     OPTS["Foundation"])
    with c5:
        st.markdown('<div class="section-header">Basement</div>', unsafe_allow_html=True)
        inputs["Bsmt Qual"]       = st.selectbox("Basement Quality",   OPTS["Bsmt Qual"])
        inputs["Bsmt Cond"]       = st.selectbox("Basement Condition", OPTS["Bsmt Cond"])
        inputs["Bsmt Exposure"]   = st.selectbox("Basement Exposure",  OPTS["Bsmt Exposure"])
        inputs["BsmtFin Type 1"]  = st.selectbox("BsmtFin Type 1",     OPTS["BsmtFin Type 1"])
        inputs["BsmtFin Type 2"]  = st.selectbox("BsmtFin Type 2",     OPTS["BsmtFin Type 2"])

with tab4:
    c1, c2 = st.columns(2)
    with c1:
        st.markdown('<div class="section-header">Garage</div>', unsafe_allow_html=True)
        inputs["Garage Type"]   = st.selectbox("Garage Type",     OPTS["Garage Type"])
        inputs["Garage Finish"] = st.selectbox("Garage Finish",   OPTS["Garage Finish"])
        inputs["Garage Qual"]   = st.selectbox("Garage Quality",  OPTS["Garage Qual"])
        inputs["Garage Cond"]   = st.selectbox("Garage Condition",OPTS["Garage Cond"])
        inputs["Garage Cars"]   = st.number_input("Garage Car Capacity", value=DEFAULTS["Garage Cars"],   step=1)
        inputs["Garage Area"]   = st.number_input("Garage Area (sqft)",  value=DEFAULTS["Garage Area"],   step=10.0)
        inputs["Garage Yr Blt"] = st.number_input("Garage Year Built",   value=DEFAULTS["Garage Yr Blt"], step=1.0)
    with c2:
        st.markdown('<div class="section-header">Outdoor & Misc</div>', unsafe_allow_html=True)
        inputs["Wood Deck SF"]    = st.number_input("Wood Deck SF",      value=DEFAULTS["Wood Deck SF"],    step=10.0)
        inputs["Open Porch SF"]   = st.number_input("Open Porch SF",     value=float(DEFAULTS["Open Porch SF"]),   step=10.0)
        inputs["Enclosed Porch"]  = st.number_input("Enclosed Porch SF", value=float(DEFAULTS["Enclosed Porch"]),  step=10.0)
        inputs["3Ssn Porch"]      = st.number_input("3-Season Porch SF", value=float(DEFAULTS["3Ssn Porch"]),      step=10.0)
        inputs["Screen Porch"]    = st.number_input("Screen Porch SF",   value=float(DEFAULTS["Screen Porch"]),    step=10.0)
        inputs["Pool Area"]       = st.number_input("Pool Area (sqft)",  value=float(DEFAULTS["Pool Area"]),       step=10.0)
        inputs["Pool QC"]         = st.selectbox("Pool Quality",         OPTS["Pool QC"])
        inputs["Paved Drive"]     = st.selectbox("Paved Drive",          OPTS["Paved Drive"])
        inputs["Fence"]           = st.selectbox("Fence",                OPTS["Fence"])

with tab5:
    c1, c2, c3 = st.columns(3)
    with c1:
        st.markdown('<div class="section-header">Sale</div>', unsafe_allow_html=True)
        inputs["Sale Type"]      = st.selectbox("Sale Type",      OPTS["Sale Type"])
        inputs["Sale Condition"] = st.selectbox("Sale Condition", OPTS["Sale Condition"])
        inputs["Mo Sold"]        = st.slider("Month Sold",  1, 12, DEFAULTS["Mo Sold"])
        inputs["Yr Sold"]        = st.number_input("Year Sold", value=DEFAULTS["Yr Sold"], step=1)
    with c2:
        st.markdown('<div class="section-header">Miscellaneous</div>', unsafe_allow_html=True)
        inputs["Misc Feature"] = st.selectbox("Misc Feature", OPTS["Misc Feature"])
        inputs["Misc Val"]     = st.number_input("Misc Value ($)", value=float(DEFAULTS["Misc Val"]), step=100.0)
    with c3:
        st.markdown('<div class="section-header">Summary</div>', unsafe_allow_html=True)
        st.metric("Living Area",    f"{inputs.get('Gr Liv Area', DEFAULTS['Gr Liv Area']):,.0f} sqft")
        st.metric("Overall Quality",f"{inputs.get('Overall Qual', DEFAULTS['Overall Qual'])} / 10")
        st.metric("Year Built",     str(inputs.get("Year Built", DEFAULTS["Year Built"])))

st.markdown("---")
col_btn, col_res = st.columns([1, 2])

with col_btn:
    predict_clicked = st.button("Predict Price", use_container_width=True)

with col_res:
    if predict_clicked:
        # Gr Liv Area must be log-transformed to match training preprocessing
        record = dict(inputs)
        record["Gr Liv Area"] = np.log(float(record["Gr Liv Area"]))
        df = pd.DataFrame([record])

        with st.spinner("Running prediction..."):
            try:
                if mode == "ZenML MCP (direct)":
                    price = predict_zenml(df, model_version)
                else:
                    price = predict_http(df, server_url)

                st.markdown(
                    f"""
                    <div class="result-card">
                        <div class="result-label">Predicted Sale Price</div>
                        <div class="result-price">${price:,.0f}</div>
                        <div class="result-note">Estimated market value based on the provided features</div>
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            except ImportError:
                st.error("ZenML is not installed. Run: pip install 'zenml[server]'")
            except requests.exceptions.ConnectionError:
                st.error(
                    "Cannot connect to the MLflow server at the given URL.\n\n"
                    "Start it first:\n```\n"
                    "$env:MLFLOW_TRACKING_URI = '...'\n"
                    "mlflow models serve -m models:/price_predictor/latest -p 5001 --env-manager=local\n```"
                )
            except Exception as exc:
                st.error(f"Prediction failed: {exc}")
    else:
        st.markdown(
            '<div class="info-box" style="margin-top:8px;">Fill in the property details and click <strong>Predict Price</strong> to get your estimate.</div>',
            unsafe_allow_html=True,
        )
