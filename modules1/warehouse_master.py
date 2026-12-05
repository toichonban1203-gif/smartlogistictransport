# -*- coding: utf-8 -*-
import re
import time
import pandas as pd
import streamlit as st
from geopy.geocoders import ArcGIS
from modules.utils_master import (
    validate_id_and_rules, render_data_source_ui,
    render_semantic_mapping, extract_mapped_records, render_export_excel_button
)

VIETNAM_BOUNDS = (8.0, 24.5, 102.0, 110.0)
WAREHOUSE_FIELDS = {
    "ID_WAREHOUSE": ["mã kho", "warehouse id", "warehouse code", "warehouse", "kho", "id kho", "id_warehouse"],
    "NAME":         ["tên kho", "warehouse name", "name", "tên chi nhánh", "depot name", "wh name"],
    "LOCATION":     ["địa chỉ", "địa điểm", "address", "location", "vị trí", "địa chỉ kho"]
}
ADDRESS_ABBR = [
    (r"\bTP\.?\b", "Thành phố"), (r"\bQ\.?\b", "Quận"), (r"\bH\.?\b", "Huyện"),
    (r"\bTX\.?\b", "Thị xã"), (r"\bTT\.?\b", "Thị trấn"), (r"\bP\.?\b", "Phường"),
    (r"\bX\.?\b", "Xã"), (r"\bĐg\.?\b", "Đường"),
]

def clean_address(address: str) -> str:
    if pd.isna(address) or not str(address).strip():
        return ""
    text = re.sub(r"[\r\n\t\u00A0\u2000-\u200B\u202F\u3000]", " ", str(address))
    text = re.sub(r"\s*[|;→–—]\s*|\s+-\s+", ", ", text)
    text = re.sub(r"[^0-9A-Za-zÀ-ỹĐđ\s,./'-]", " ", text)
    for pattern, repl in ADDRESS_ABBR:
        text = re.sub(pattern, repl, text, flags=re.IGNORECASE)
    text = re.sub(r"\s+", " ", text).strip(" ,.")
    if text and not re.search(r"\b(Việt Nam|Vietnam)\b", text, re.I):
        text += ", Việt Nam"
    return text

@st.cache_resource(show_spinner=False)
def get_geocoder():
    try:
        return ArcGIS(user_agent="smart-logistics-warehouse/1.0", timeout=10)
    except Exception:
        return None

def geocode_address(address: str, retries: int = 2) -> dict:
    cleaned = clean_address(address)
    if not cleaned:
        return {"ok": False, "lat": None, "lng": None, "status": "❌ Địa chỉ trống"}
    geocoder = get_geocoder()
    if not geocoder:
        return {"ok": False, "lat": None, "lng": None, "status": "❌ Không kết nối được ArcGIS"}

    for attempt in range(retries):
        try:
            loc = geocoder.geocode(cleaned, timeout=10)
            if not loc:
                return {"ok": False, "lat": None, "lng": None, "status": "⚠️ Không tìm thấy vị trí"}
            lat, lng = float(loc.latitude), float(loc.longitude)
            in_vn = (VIETNAM_BOUNDS[0] <= lat <= VIETNAM_BOUNDS[1]) and (VIETNAM_BOUNDS[2] <= lng <= VIETNAM_BOUNDS[3])
            if not in_vn:
                return {"ok": False, "lat": lat, "lng": lng, "status": "⚠️ Tọa độ nằm ngoài VN"}
            return {"ok": True, "lat": lat, "lng": lng, "status": "✅ Geocode thành công"}
        except Exception:
            if attempt < retries - 1:
                time.sleep(1)
    return {"ok": False, "lat": None, "lng": None, "status": "❌ Lỗi kết nối Geocoding"}

def _validate_rules(row) -> list[str]:
    errs = []
    if not str(row.get("LOCATION", "")).strip():
        errs.append("Thiếu địa chỉ LOCATION")
    if pd.isna(row.get("LAT")) or pd.isna(row.get("LNG")):
        errs.append("Chưa lấy được tọa độ")
    return errs

def render_warehouse_input_section():
    st.subheader("🏭 2. Nhập Dữ Liệu Kho & Tọa Độ (Warehouse Master Data)")

    seed_df = pd.DataFrame({
        "ID_WAREHOUSE": ["WH_HN_01", "WH_HN_02"],
        "NAME":         ["Kho Tổng Hà Nội", "Kho Cầu Giấy"],
        "LOCATION":     ["Số 1 Tràng Tiền, Hoàn Kiếm, Hà Nội", "123 Cầu Giấy, Hà Nội"]
    })

    do_geocode = st.checkbox("🌍 Tự động quét ArcGIS Geocoding để tìm tọa độ (LAT, LNG)", value=True, key="wh_do_geo")
    raw_df = render_data_source_ui("Kho", seed_df, "wh")

    if raw_df is not None and not raw_df.empty:
        st.divider()
        st.markdown("### 🔍 Quét & Ánh Xạ Cột Kho Chuẩn Hóa")
        chosen_map = render_semantic_mapping(raw_df, WAREHOUSE_FIELDS, "wh")

        st.divider()
        if st.button("🚀 Chuẩn Hóa Dữ Liệu Kho & Quét Tọa Độ", type="primary", key="btn_process_wh"):
            records = extract_mapped_records(raw_df, chosen_map)
            processed_rows = []
            progress = st.progress(0.0)
            status_txt = st.empty()

            for idx, rec in enumerate(records):
                cleaned_loc = clean_address(rec.get("LOCATION"))
                lat, lng, geo_status = None, None, "— Chưa quét"
                if do_geocode and cleaned_loc:
                    status_txt.text(f"🌍 Đang geocode kho [{idx+1}/{len(records)}]: {cleaned_loc}...")
                    res = geocode_address(cleaned_loc)
                    lat, lng, geo_status = res["lat"], res["lng"], res["status"]

                processed_rows.append({
                    "ID_WAREHOUSE": str(rec.get("ID_WAREHOUSE") or "").strip(),
                    "NAME":         str(rec.get("NAME") or "").strip() or "Kho hàng",
                    "LOCATION":     cleaned_loc,
                    "LAT":          lat,
                    "LNG":          lng,
                    "TRẠNG_THÁI_GEOCODE": geo_status
                })
                progress.progress((idx + 1) / len(records))

            status_txt.empty()
            progress.empty()
            st.session_state["wh_final_df"] = validate_id_and_rules(pd.DataFrame(processed_rows), "ID_WAREHOUSE", _validate_rules)

    if "wh_final_df" in st.session_state:
        st.markdown("### 📋 Danh Sách Kho Đã Quét Tọa Độ")
        edited_df = st.data_editor(
            st.session_state["wh_final_df"],
            num_rows="dynamic",
            column_order=["ID_WAREHOUSE", "NAME", "LOCATION", "LAT", "LNG", "TRẠNG_THÁI_GEOCODE", "KIỂM_TRA"],
            key="wh_final_editor"
        )
        map_df = edited_df.dropna(subset=["LAT", "LNG"]).rename(columns={"LAT": "lat", "LNG": "lon"})
        if not map_df.empty:
            st.markdown("##### 🗺️ Bản đồ vị trí các kho:")
            st.map(map_df[["lat", "lon"]])

        render_export_excel_button(
            edited_df, "WAREHOUSE_WITH_COORDINATES.xlsx", "DIM_WAREHOUSE",
            drop_cols=["KIỂM_TRA", "TRẠNG_THÁI_GEOCODE"], key="dl_warehouse_coords"
        )
