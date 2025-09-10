\
    import streamlit as st
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt

    st.set_page_config(page_title="CRRC Thermal Calculator — Grid Hub", layout="wide")

    # --- Constants & helpers ---
    K = {"xps": 0.034, "pu": 0.025}
    R_OTHER = {"roof": 0.2, "wall": 0.3}

    DEFAULTS = {
        "outsideTemp": 34.0,
        "solarIrradiance": 800.0,
        "roofArea": 100.0,
        "wallArea": 200.0,
        "internalGainsPerArea": 5.0,
        "reflectance_noCRRC": 0.20,
        "emissivity": 0.8,
        "ach": 0.5,
        "floorHeight": 3.0
    }

    def parse_option(opt):
        if opt == "none": return None
        try:
            typ, mm = opt.split("-")
            return {"type": typ.lower(), "mm": float(mm)}
        except:
            return None

    def option_rvalue(opt, kind):
        p = parse_option(opt)
        if not p:
            return 0.0
        k = K.get(p["type"], K["xps"])
        thickness_m = p["mm"] / 1000.0
        return thickness_m / k

    def calc_U(Rins, kind):
        Rtot = R_OTHER.get(kind, 0.0) + Rins
        return 1.0 / max(Rtot, 1e-6)

    st.title("CRRC Thermal Calculator — Grid Hub (v2)")
    st.markdown("Improved and **heuristic** model that reproduces expected trends: better insulation and high-reflectivity CRRC reduce indoor temperature in hot conditions. This is a fast comparison tool — for rigorous design use detailed simulation.")

    col1, col2 = st.columns([1,1])

    with col1:
        outsideTemp = st.number_input("Outside temperature (°C)", value=DEFAULTS["outsideTemp"])
        solar = st.number_input("Solar irradiance (W/m²)", value=DEFAULTS["solarIrradiance"])
        roofArea = st.number_input("Roof area (m²)", value=DEFAULTS["roofArea"])
        wallArea = st.number_input("Wall area (m²)", value=DEFAULTS["wallArea"])
        internalGainsArea = st.number_input("Internal gains (W/m²)", value=DEFAULTS["internalGainsPerArea"])
        ach = st.number_input("Air changes per hour (ACH)", value=DEFAULTS["ach"])
        floorHeight = st.number_input("Floor/ceiling height (m)", value=DEFAULTS["floorHeight"])

    with col2:
        roofOpt = st.selectbox("Roof insulation", ["none", "XPS-50", "XPS-80", "XPS-100", "XPS-150", "PU-50", "PU-80", "PU-100"])
        wallOpt = st.selectbox("Wall insulation", ["none", "XPS-50", "PU-50"])
        useCRRC = st.checkbox("Use CRRC coating", value=True)
        tsrCRRC = st.slider("CRRC TSR (%)", 0, 100, 88)
        emissivity = st.number_input("Emissivity (coating)", value=0.8, format="%.2f")
        dirt_pickup = st.checkbox("Include dirt pickup case (70% TSR)", value=True)

    # --- Thermal properties ---
    Rroof = option_rvalue(roofOpt, "roof")
    Rwall = option_rvalue(wallOpt, "wall")
    Uroof = calc_U(Rroof, "roof")
    Uwall = calc_U(Rwall, "wall")
    Rtotal = Rroof + Rwall

    # --- Solar/reflectance cases ---
    reflect_no = DEFAULTS["reflectance_noCRRC"]
    reflect_crrc = tsrCRRC / 100.0 if useCRRC else reflect_no
    reflect_dirty = 0.7 * reflect_crrc if dirt_pickup else reflect_crrc

    # Solar absorbed on surfaces (W)
    fracRoofSolar, fracWallSolar = 0.9, 0.1
    Qsolar_surface = solar * (roofArea*fracRoofSolar + wallArea*fracWallSolar)  # W total falling on surfaces
    Qsolar_abs_no = Qsolar_surface * (1 - reflect_no)
    Qsolar_abs_crrc = Qsolar_surface * (1 - reflect_crrc)
    Qsolar_abs_dirty = Qsolar_surface * (1 - reflect_dirty)

    # --- Ventilation conductance (W/K) from ACH ---
    rho_cp = 1.2 * 1005.0  # approx J/(m3*K)
    volume = roofArea * floorHeight
    Hvent = ach / 3600.0 * volume * rho_cp  # W/K

    # --- Conductive conductance (W/K) ---
    Hcond = Uroof * roofArea + Uwall * wallArea  # W/K

    # --- Heuristic transmission fraction for solar (so insulation reduces solar transmitted) ---
    # baseline U for uninsulated case we'll assume U_ref ~ 2.0 W/m2K (typical uninsulated metal roof)
    U_ref = 2.0
    U_eff = (Uroof*roofArea + Uwall*wallArea) / max((roofArea+wallArea),1e-6)
    f_trans = U_eff / (U_ref + U_eff)   # in [0,1], decreases when U_eff decreases (more insulation)
    # transmitted solar into interior
    Qsolar_in_no = Qsolar_abs_no * f_trans
    Qsolar_in_crrc = Qsolar_abs_crrc * f_trans
    Qsolar_in_dirty = Qsolar_abs_dirty * f_trans

    # Internal gains total (W)
    Qint = internalGainsArea * (roofArea + wallArea)

    # Solve steady-state temperature with simple balance:
    # Heat loss to outside = (Hcond + Hvent)*(T_in - T_out)
    # Heat gains = Qint + Qsolar_in
    # => (Hcond + Hvent)*(T_in - T_out) = Qint + Qsolar_in
    # => T_in = T_out + (Qint + Qsolar_in) / (Hcond + Hvent)
    # This formula keeps the correct sign behaviour because Qsolar_in depends on f_trans which decreases with insulation.
    def calc_Tin(Qsolar_in):
        denom = (Hcond + Hvent)
        # avoid division by zero
        if denom < 1e-6:
            return outsideTemp + (Qint + Qsolar_in) * 1e-3
        return outsideTemp + (Qint + Qsolar_in) / denom

    T_no = calc_Tin(Qsolar_in_no)
    T_crrc = calc_Tin(Qsolar_in_crrc)
    T_dirty = calc_Tin(Qsolar_in_dirty) if dirt_pickup else T_crrc

    # Roof surface temperature heuristic: outside + absorbed solar divided by external coefficient
    h_ext = 8.0  # W/m2K external convective+radiative coefficient (heuristic)
    T_roof_no = outsideTemp + (Qsolar_abs_no / max(roofArea,1e-6)) / h_ext
    T_roof_crrc = outsideTemp + (Qsolar_abs_crrc / max(roofArea,1e-6)) / h_ext
    T_roof_dirty = outsideTemp + (Qsolar_abs_dirty / max(roofArea,1e-6)) / h_ext

    # Build result table
    rows = [
        {"Case":"Without CRRC", "Avg Room Temp (°C)": T_no, "Drop (°C)": 0.0, "Max Roof Temp (°C)": T_roof_no, "Roof Drop (°C)": 0.0},
        {"Case":"With CRRC", "Avg Room Temp (°C)": T_crrc, "Drop (°C)": T_no - T_crrc, "Max Roof Temp (°C)": T_roof_crrc, "Roof Drop (°C)": T_roof_no - T_roof_crrc},
    ]
    if dirt_pickup:
        rows.append({"Case":"After dirt pick-up", "Avg Room Temp (°C)": T_dirty, "Drop (°C)": T_no - T_dirty, "Max Roof Temp (°C)": T_roof_dirty, "Roof Drop (°C)": T_roof_no - T_roof_dirty})

    df = pd.DataFrame(rows)

    st.subheader("Thermal Comfort Comparison")
    st.table(df.style.format({"Avg Room Temp (°C)":"{:.2f}", "Drop (°C)":"{:.2f}", "Max Roof Temp (°C)":"{:.2f}", "Roof Drop (°C)":"{:.2f}"}))

    st.subheader("Detailed breakdown")
    breakdown = {
        "Rroof (m²K/W)": Rroof,
        "Rwall (m²K/W)": Rwall,
        "Uroof (W/m²K)": Uroof,
        "Uwall (W/m²K)": Uwall,
        "Hcond (W/K)": Hcond,
        "Hvent (W/K)": Hvent,
        "Qsolar_surface_total (W)": Qsolar_surface,
        "Qsolar_abs_no (W)": Qsolar_abs_no,
        "Qsolar_abs_crrc (W)": Qsolar_abs_crrc,
        "Qsolar_in_no (W)": Qsolar_in_no,
        "Qsolar_in_crrc (W)": Qsolar_in_crrc,
        "Qint (W)": Qint,
    }
    st.table(pd.DataFrame.from_dict(breakdown, orient='index', columns=['Value']).round(2))

    # Simple chart comparing room temps
    st.subheader("Comparison chart")
    fig, ax = plt.subplots(figsize=(6,3))
    ax.bar([0,1] + ([2] if dirt_pickup else []),
           [T_no, T_crrc] + ([T_dirty] if dirt_pickup else []))
    ax.set_xticks([0,1] + ([2] if dirt_pickup else []))
    ax.set_xticklabels(['Without CRRC','With CRRC'] + (['After dirt'] if dirt_pickup else []))
    ax.set_ylabel('Avg Room Temp (°C)')
    st.pyplot(fig)

    st.markdown(\"\"\"**Notes:**\n    - This is a simplified, fast comparison model (heuristic). It ensures insulation reduces the fraction of solar transmitted indoors and thus typically reduces indoor temps during hot, sunny conditions.\n    - For design-grade results use detailed dynamic simulation (EnergyPlus / WUFI / TRNSYS).\n    \"\"\")
