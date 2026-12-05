# -*- coding: utf-8 -*-
import pandas as pd
import streamlit as st
from modules.utils_master import (
    parse_num, validate_id_and_rules, render_data_source_ui,
    render_semantic_mapping, extract_mapped_records, render_export_excel_button
)

BASE_FIELDS = {
    "ID_PRODUCT": ["mã sản phẩm", "product id", "sku", "item code", "mã sp", "code", "id_product", "id product"],
    "PRODUCT":    ["tên sản phẩm", "product name", "item name", "tên sp", "name", "product", "sản phẩm"],
    "WEIGHT_KG":  ["trọng lượng", "weight", "kg", "khối lượng", "weight_kg", "trọng lượng kg"],
    "VOLUME_M3":  ["thể tích nén", "thể tích", "volume", "m3", "cbm", "max volume", "volume_m3", "thể tích m3"]
}
CUBE_FIELDS = {
    **BASE_FIELDS,
    "LENGTH": ["dài", "length", "chiều dài", "length_m", "dài (m)"],
    "WIDTH":  ["rộng", "width", "chiều rộng", "width_m", "rộng (m)"],
    "HEIGHT": ["cao", "height", "chiều cao", "height_m", "cao (m)"]
}

def _process_record(rec: dict, is_cube_out: bool) -> dict:
    l = round(parse_num(rec.get("LENGTH")), 3) if is_cube_out else 0.0
    w = round(parse_num(rec.get("WIDTH")), 3) if is_cube_out else 0.0
    h = round(parse_num(rec.get("HEIGHT")), 3) if is_cube_out else 0.0

    vol_raw = parse_num(rec.get("VOLUME_M3"))
    vol = round(l * w * h, 4) if (is_cube_out and l > 0 and w > 0 and h > 0) else round(vol_raw, 4)

    return {
        "ID_PRODUCT": str(rec.get("ID_PRODUCT") or "").strip(),
        "PRODUCT":    str(rec.get("PRODUCT") or "").strip() or "Sản phẩm chưa đặt tên",
        "CARGO_TYPE": "Cube Out" if is_cube_out else "Weight Out",
        "LENGTH":     l,
        "WIDTH":      w,
        "HEIGHT":     h,
        "VOLUME_M3":  vol,
        "WEIGHT_KG":  round(parse_num(rec.get("WEIGHT_KG")), 3)
    }

def _get_validator(is_cube_out: bool):
    def _validate(row) -> list[str]:
        errs = []
        if row.get("WEIGHT_KG", 0) <= 0:
            errs.append("WEIGHT_KG phải > 0")
        if is_cube_out and (row.get("LENGTH", 0) <= 0 or row.get("WIDTH", 0) <= 0 or row.get("HEIGHT", 0) <= 0):
            errs.append("Cube Out bắt buộc đủ Dài, Rộng, Cao > 0")
        if row.get("VOLUME_M3", 0) <= 0:
            errs.append("VOLUME_M3 phải > 0")
        return errs
    return _validate

def render_product_input_section():
    st.subheader("📦 3. Nhập Dữ Liệu Sản Phẩm (Product Master Data)")

    cargo_mode = st.selectbox(
        "⚖️ Chọn đặc tính nhóm hàng hóa (Tối ưu xếp dỡ):",
        ["📦 Cube Out (Hàng cồng kềnh - Quét kỹ Dài × Rộng × Cao)", "🏋️ Weight Out (Hàng nặng - Chỉ cần Thể tích nén & Khối lượng)"],
        key="prod_cargo_type"
    )
    is_cube = "Cube Out" in cargo_mode
    mode_key = "cube" if is_cube else "weight"

    if is_cube:
        st.caption("📏 *Chế độ Cube Out: Yêu cầu đủ Dài, Rộng, Cao (Mét) để tự tính thể tích.*")
        seed_df = pd.DataFrame({
            "ID_PRODUCT": ["SKU_01", "SKU_02", "SKU_03"],
            "PRODUCT":    ["Ghế Sofa Gỗ", "Tủ Lạnh 2 Cánh", "Bàn Làm Việc"],
            "LENGTH": [1.20, 0.75, 1.40], "WIDTH": [0.80, 0.70, 0.60], "HEIGHT": [0.90, 1.80, 0.75],
            "WEIGHT_KG":  [25.0, 85.0, 30.0]
        })
        col_cfg = {
            "LENGTH": st.column_config.NumberColumn("Chiều Dài (m)*", min_value=0.0, step=0.01, required=True),
            "WIDTH":  st.column_config.NumberColumn("Chiều Rộng (m)*", min_value=0.0, step=0.01, required=True),
            "HEIGHT": st.column_config.NumberColumn("Chiều Cao (m)*", min_value=0.0, step=0.01, required=True),
            "WEIGHT_KG": st.column_config.NumberColumn("Trọng lượng 1 Unit (kg)", min_value=0.0, step=0.1)
        }
    else:
        st.caption("🗜️ *Chế độ Weight Out: Chỉ cần nhập Thể tích nén (m³) và Trọng lượng (kg).*")
        seed_df = pd.DataFrame({
            "ID_PRODUCT": ["SKU_W01", "SKU_W02", "SKU_W03"],
            "PRODUCT":    ["Cuộn Thép Cán Nguội", "Bao Xi Măng 50kg", "Thùng Linh Kiện Kim Loại"],
            "VOLUME_M3":  [0.150, 0.035, 0.080],
            "WEIGHT_KG":  [500.0, 50.0, 120.0]
        })
        col_cfg = {
            "VOLUME_M3": st.column_config.NumberColumn("Thể tích nén 1 Unit (m³)*", min_value=0.0, step=0.001, required=True),
            "WEIGHT_KG": st.column_config.NumberColumn("Trọng lượng 1 Unit (kg)*", min_value=0.0, step=0.1, required=True)
        }

    raw_df = render_data_source_ui("Sản phẩm", seed_df, f"prod_{mode_key}", col_cfg)

    if raw_df is not None and not raw_df.empty:
        st.divider()
        st.markdown("### 🔍 Quét & Ánh Xạ Cột Sản Phẩm Chuẩn Hóa")
        chosen_map = render_semantic_mapping(raw_df, CUBE_FIELDS if is_cube else BASE_FIELDS, f"prod_{mode_key}")

        st.divider()
        if st.button("🚀 Chuẩn Hóa & Tính Thể Tích Sản Phẩm", type="primary", key="btn_process_prod"):
            records = extract_mapped_records(raw_df, chosen_map)
            processed_df = pd.DataFrame([_process_record(r, is_cube) for r in records])
            st.session_state["prod_final_df"] = validate_id_and_rules(processed_df, "ID_PRODUCT", _get_validator(is_cube))
            st.session_state["prod_is_cube"] = is_cube

    if "prod_final_df" in st.session_state:
        st.markdown("### 📋 Danh Sách Sản Phẩm Đã Chuẩn Hóa")
        saved_cube = st.session_state.get("prod_is_cube", True)
        disp_cols = ["ID_PRODUCT", "PRODUCT", "CARGO_TYPE", *( ["LENGTH", "WIDTH", "HEIGHT"] if saved_cube else [] ), "VOLUME_M3", "WEIGHT_KG", "KIỂM_TRA"]
        export_cols = ["ID_PRODUCT", "PRODUCT", "CARGO_TYPE", "LENGTH", "WIDTH", "HEIGHT", "VOLUME_M3", "WEIGHT_KG"]

        edited_df = st.data_editor(st.session_state["prod_final_df"], num_rows="dynamic", column_order=disp_cols, key="prod_final_editor")
        render_export_excel_button(edited_df, "DIM_PRODUCT.xlsx", "DIM_PRODUCT", export_cols=export_cols, key="dl_dim_product")
