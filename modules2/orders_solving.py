# -*- coding: utf-8 -*-
import pandas as pd
import plotly.express as px
import streamlit as st
from modules.utils_master import parse_num

PROVINCE_KEYWORDS = {
    "Hà Nội":      ["hà nội", "ha noi", "hn"],
    "Hải Phòng":   ["hải phòng", "hai phong", "hp"],
    "Quảng Ninh":  ["quảng ninh", "quang ninh"],
    "Hải Dương":   ["hải dương", "hai duong"],
    "Bắc Ninh":    ["bắc ninh", "bac ninh"],
    "Hưng Yên":    ["hưng yên", "hung yen"],
    "Bắc Giang":   ["bắc giang", "bac giang"],
    "Thái Nguyên": ["thái nguyên", "thai nguyen"],
    "Nam Định":    ["nam định", "nam dinh"],
    "Ninh Bình":   ["ninh bình", "ninh binh"],
    "Thái Bình":   ["thái bình", "thai binh"],
    "Vĩnh Phúc":   ["vĩnh phúc", "vinh phuc"],
    "Hà Nam":      ["hà nam", "ha nam"],
    "Phú Thọ":     ["phú thọ", "phu tho"]
}

SHIFT_OPTIONS = [
    "Ca Sáng (06:00 - 12:00)",
    "Ca Chiều (13:00 - 17:30)",
    "Ca Đêm (18:00 - 22:00)"
]

def detect_province(location_str: str) -> str:
    """Trích xuất Tỉnh/Thành phố từ chuỗi địa chỉ."""
    if not location_str or pd.isna(location_str):
        return "Chưa xác định"
    loc_clean = str(location_str).lower()
    for province, keywords in PROVINCE_KEYWORDS.items():
        if any(kw in loc_clean for kw in keywords):
            return province
    return "Tỉnh/Thành khác"

def normalize_shift(shift_raw) -> str:
    """Chuẩn hóa tên ca về định dạng kèm khung giờ bắt đầu - kết thúc."""
    s = str(shift_raw or "").strip().lower()
    if any(k in s for k in ["chiều", "pm", "13:00", "17:30"]):
        return SHIFT_OPTIONS[1]
    if any(k in s for k in ["đêm", "tối", "flexible", "night", "18:00", "22:00"]):
        return SHIFT_OPTIONS[2]
    return SHIFT_OPTIONS[0]

def _render_pie(df: pd.DataFrame, group_col: str, title: str, values_col: str = None, palette=None):
    """Hàm vẽ biểu đồ tròn dùng chung."""
    fig = px.pie(
        df,
        names=group_col,
        values=values_col,
        title=title,
        hole=0.4,
        color_discrete_sequence=palette
    )
    fig.update_traces(textinfo="percent+label+value")
    st.plotly_chart(fig, use_container_width=True)

def render_orders_solving_tab():
    st.header("🧩 Phân Tích Đơn Hàng Theo Vị Trí & Ca Giao (Orders Solving)")
    st.caption("📊 *Trích xuất tự động Tỉnh/Thành, chuẩn hóa Ca giao hàng và trực quan hóa trên 3 trục: Số lượng — Thể tích — Trọng lượng.*")

    if "ord_final_df" not in st.session_state or st.session_state["ord_final_df"].empty:
        st.warning("⚠️ Chưa tìm thấy dữ liệu Đơn hàng. Vui lòng hoàn tất **Bước 4: Khai báo Đơn hàng** trước!")
        return

    df_orders = st.session_state["ord_final_df"].copy()
    df_orders["TOTAL_VOLUME_M3"] = df_orders["TOTAL_VOLUME_M3"].apply(parse_num)
    df_orders["TOTAL_WEIGHT_KG"] = df_orders["TOTAL_WEIGHT_KG"].apply(parse_num)
    df_orders["QUANTITY"]        = df_orders["QUANTITY"].apply(lambda x: max(1, int(parse_num(x) or 1)))
    df_orders["PROVINCE"]        = df_orders["LOCATION"].apply(detect_province)
    df_orders["SHIFT_CLEAN"]     = df_orders["SHIFT"].apply(normalize_shift)

    # Bộ lọc nhanh theo Ca giao hàng (Dropdown)
    selected_shift = st.selectbox(
        "⏰ Lọc dữ liệu phân tích theo Ca giao hàng:",
        options=["Tất cả các ca", *SHIFT_OPTIONS],
        index=0,
        key="solving_filter_shift"
    )
    if selected_shift != "Tất cả các ca":
        df_orders = df_orders[df_orders["SHIFT_CLEAN"] == selected_shift]

    if df_orders.empty:
        st.info(f"Không có đơn hàng nào thuộc **{selected_shift}**.")
        return

    # 1. KPI Cards & Bảng tổng hợp
    st.divider()
    st.markdown("### 📋 1. Bảng Tổng Hợp Chi Tiết Đơn Hàng")
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng Số Đơn", f"{len(df_orders):,} đơn")
    k2.metric("Tổng Sản Phẩm", f"{df_orders['QUANTITY'].sum():,} units")
    k3.metric("Tổng Thể Tích", f"{df_orders['TOTAL_VOLUME_M3'].sum():,.2f} m³")
    k4.metric("Tổng Trọng Lượng", f"{df_orders['TOTAL_WEIGHT_KG'].sum():,.1f} kg")

    display_map = {
        "ORDER_ID": "Mã Đơn", "CUSTOMER_NAME": "Khách Hàng", "LOCATION": "Địa Chỉ Giao",
        "PROVINCE": "Tỉnh/Thành", "SHIFT_CLEAN": "Ca Giao", "PRODUCT_ID": "Mã SP",
        "QUANTITY": "Số Lượng", "TOTAL_VOLUME_M3": "Thể Tích (m³)",
        "TOTAL_WEIGHT_KG": "Trọng Lượng (kg)", "TYPE": "Loại Đơn"
    }
    st.dataframe(
        df_orders[list(display_map.keys())].rename(columns=display_map),
        use_container_width=True
    )

    # 2. Biểu đồ theo SỐ LƯỢNG ĐƠN HÀNG
    st.divider()
    st.markdown("### 📊 2. Phân Bổ Theo Đơn Vị: SỐ LƯỢNG ĐƠN HÀNG")
    c1, c2 = st.columns(2)
    with c1:
        _render_pie(df_orders, "PROVINCE", "Số Lượng Đơn Theo Tỉnh/Thành", palette=px.colors.qualitative.Pastel)
    with c2:
        _render_pie(df_orders, "SHIFT_CLEAN", "Số Lượng Đơn Theo Ca Giao", palette=px.colors.qualitative.Set3)

    # 3. Biểu đồ theo THỂ TÍCH (m³)
    st.divider()
    st.markdown("### 📦 3. Phân Bổ Theo Đơn Vị: THỂ TÍCH (m³)")
    c3, c4 = st.columns(2)
    with c3:
        _render_pie(df_orders, "PROVINCE", "Tổng Thể Tích (m³) Theo Tỉnh/Thành", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Bold)
    with c4:
        _render_pie(df_orders, "SHIFT_CLEAN", "Tổng Thể Tích (m³) Theo Ca Giao", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Safe)

    # 4. Biểu đồ theo TRỌNG LƯỢNG (kg)
    st.divider()
    st.markdown("### ⚖️ 4. Phân Bổ Theo Đơn Vị: TRỌNG LƯỢNG (kg)")
    c5, c6 = st.columns(2)
    with c5:
        _render_pie(df_orders, "PROVINCE", "Tổng Trọng Lượng (kg) Theo Tỉnh/Thành", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Prism)
    with c6:
        _render_pie(df_orders, "SHIFT_CLEAN", "Tổng Trọng Lượng (kg) Theo Ca Giao", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Vivid)
