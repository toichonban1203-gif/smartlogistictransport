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

def detect_province(location_str: str) -> str:
    """Trích xuất Tỉnh/Thành phố từ chuỗi địa chỉ."""
    if not location_str or pd.isna(location_str):
        return "Chưa xác định"
    loc_clean = str(location_str).lower()
    for province, keywords in PROVINCE_KEYWORDS.items():
        if any(kw in loc_clean for kw in keywords):
            return province
    return "Tỉnh/Thành khác"

def _render_province_pie(df: pd.DataFrame, title: str, values_col: str = None, palette=None):
    """Hàm vẽ biểu đồ tròn phân bổ theo Tỉnh/Thành dùng chung."""
    fig = px.pie(
        df,
        names="PROVINCE",
        values=values_col,
        title=title,
        hole=0.4,
        color_discrete_sequence=palette
    )
    fig.update_traces(textinfo="percent+label+value")
    st.plotly_chart(fig, use_container_width=True)

def render_orders_solving_tab():
    st.header("🧩 Phân Tích Đơn Hàng Theo Vị Trí Địa Lý (Orders Solving)")
    st.caption("📊 *Trích xuất tự động Tỉnh/Thành và đánh giá cơ cấu đơn hàng trên 3 trục: Số lượng — Thể tích — Trọng lượng.*")

    if "ord_final_df" not in st.session_state or st.session_state["ord_final_df"].empty:
        st.warning("⚠️ Chưa tìm thấy dữ liệu Đơn hàng. Vui lòng hoàn tất **Bước 4: Khai báo Đơn hàng** trước!")
        return

    df_orders = st.session_state["ord_final_df"].copy()
    df_orders["TOTAL_VOLUME_M3"] = df_orders["TOTAL_VOLUME_M3"].apply(parse_num)
    df_orders["TOTAL_WEIGHT_KG"] = df_orders["TOTAL_WEIGHT_KG"].apply(parse_num)
    df_orders["QUANTITY"]        = df_orders["QUANTITY"].apply(lambda x: max(1, int(parse_num(x) or 1)))
    df_orders["PROVINCE"]        = df_orders["LOCATION"].apply(detect_province)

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
        "PROVINCE": "Tỉnh/Thành", "PRODUCT_ID": "Mã SP", "QUANTITY": "Số Lượng",
        "TOTAL_VOLUME_M3": "Thể Tích (m³)", "TOTAL_WEIGHT_KG": "Trọng Lượng (kg)", "TYPE": "Loại Đơn"
    }
    st.dataframe(
        df_orders[list(display_map.keys())].rename(columns=display_map),
        use_container_width=True
    )

    # 2. Trực quan hóa phân bổ theo Tỉnh/Thành trên 3 đơn vị đo
    st.divider()
    st.markdown("### 📊 2. Cơ Cấu Phân Bổ Theo Tỉnh/Thành")
    c1, c2, c3 = st.columns(3)

    with c1:
        _render_province_pie(df_orders, "Theo Số Lượng Đơn", palette=px.colors.qualitative.Pastel)
    with c2:
        _render_province_pie(df_orders, "Theo Thể Tích (m³)", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Bold)
    with c3:
        _render_province_pie(df_orders, "Theo Trọng Lượng (kg)", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Prism)
