# -*- coding: utf-8 -*-
import pandas as pd
import streamlit as st
from modules.utils_master import (
    parse_num, validate_id_and_rules, render_data_source_ui,
    render_semantic_mapping, extract_mapped_records, render_export_excel_button
)

LICENSE_RANKS = {
    "A1": 1, "A2": 2, "A3": 3, "A4": 4, "B1": 5, "B2": 6,
    "C": 7, "D": 8, "E": 9, "FB2": 10, "FC": 11, "FD": 12, "FE": 13
}
LICENSE_LIST = list(LICENSE_RANKS.keys())

VEHICLE_FIELDS = {
    "ID_VEHICLE":    ["mã xe", "vehicle id", "vehicle code", "vehicle", "xe", "id xe", "truck id", "id_vehicle"],
    "TRUCK":         ["loại xe", "truck type", "truck", "nhóm xe", "tên xe", "vehicle type"],
    "MAX_WEIGHT_KG": ["trọng tải", "trong tai", "weight", "payload", "khối lượng", "kg", "tấn", "max weight", "max_weight_kg"],
    "MAX_VOLUME_M3": ["thể tích", "the tich", "volume", "m3", "cbm", "max volume", "max_volume_m3"],
    "FIXED_COST":    ["chi phí cố định", "fixed cost", "cost fix", "fixed_cost", "chi phí định phí"],
    "VARIABLE_COST": ["chi phí biến đổi", "variable cost", "cost km", "variable_cost", "chi phí mỗi km"],
    "MAX_DISTANCE":  ["khoảng cách tối đa", "max distance", "quãng đường tối đa", "km tối đa", "max km", "max_distance"],
    "LICENSE":       ["bằng lái", "giấy phép lái xe", "bằng", "license", "loại bằng", "gplx", "min license"]
}
VEHICLE_NUMERIC = ["MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST", "MAX_DISTANCE"]

def _process_record(rec: dict) -> dict:
    lic_raw = str(rec.get("LICENSE", "")).strip().upper()
    out = {
        "ID_VEHICLE": str(rec.get("ID_VEHICLE") or "").strip(),
        "TRUCK":      str(rec.get("TRUCK") or "").strip() or "Xe tải tiêu chuẩn",
        "LICENSE":    lic_raw if lic_raw in LICENSE_RANKS else "C"
    }
    for f in VEHICLE_NUMERIC:
        out[f] = parse_num(rec.get(f))
    return out

def _validate_rules(row) -> list[str]:
    errs = []
    if row.get("MAX_WEIGHT_KG", 0) <= 0:
        errs.append("MAX_WEIGHT_KG phải > 0")
    if row.get("MAX_VOLUME_M3", 0) <= 0:
        errs.append("MAX_VOLUME_M3 phải > 0")
    return errs

def render_fleet_input_section():
    st.subheader("🚚 1. Nhập Dữ Liệu Hạm Đội Xe (Fleet Master Data)")

    seed_df = pd.DataFrame({
        "ID_VEHICLE":    ["VEH_01", "VEH_02", "VEH_03"],
        "TRUCK":         ["Xe 1.25 Tấn", "Xe 2.5 Tấn", "Xe 5 Tấn"],
        "MAX_WEIGHT_KG": [1250.0, 2500.0, 5000.0],
        "MAX_VOLUME_M3": [8.0, 15.0, 24.0],
        "FIXED_COST":    [300000.0, 450000.0, 700000.0],
        "VARIABLE_COST": [4000.0, 5500.0, 8000.0],
        "MAX_DISTANCE":  [100.0, 120.0, 150.0],
        "LICENSE":       ["B2", "C", "C"]
    })

    col_cfg = {
        "LICENSE": st.column_config.SelectboxColumn("Loại bằng tối thiểu", options=LICENSE_LIST, required=True),
        "MAX_WEIGHT_KG": st.column_config.NumberColumn("Tải trọng (kg)", min_value=0),
        "MAX_VOLUME_M3": st.column_config.NumberColumn("Thể tích (m³)", min_value=0),
    }

    raw_df = render_data_source_ui("Xe", seed_df, "fleet", col_cfg)

    if raw_df is not None and not raw_df.empty:
        st.divider()
        st.markdown("### 🔍 Quét & Ánh Xạ Cột Chuẩn Hóa (Semantic Mapping)")
        chosen_map = render_semantic_mapping(raw_df, VEHICLE_FIELDS, "fleet", num_cols=2)

        st.divider()
        if st.button("🚀 Xử lý & Chuẩn Hóa Dữ Liệu Xe", type="primary", key="btn_process_fleet"):
            records = extract_mapped_records(raw_df, chosen_map)
            processed_df = pd.DataFrame([_process_record(r) for r in records])
            st.session_state["fleet_final_df"] = validate_id_and_rules(processed_df, "ID_VEHICLE", _validate_rules)

    if "fleet_final_df" in st.session_state:
        st.markdown("### 📋 Bảng Dữ Liệu Hạm Đội Xe Đã Chuẩn Hóa")
        edited_df = st.data_editor(
            st.session_state["fleet_final_df"],
            num_rows="dynamic",
            column_order=["ID_VEHICLE", "TRUCK", *VEHICLE_NUMERIC, "LICENSE", "KIỂM_TRA"],
            key="fleet_final_editor"
        )
        render_export_excel_button(edited_df, "DIM_VEHICLE.xlsx", "DIM_VEHICLE", drop_cols=["KIỂM_TRA"], key="dl_dim_vehicle")
