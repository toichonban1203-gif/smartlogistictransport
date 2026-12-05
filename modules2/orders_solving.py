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
    st.caption("📊 *Chỉnh sửa trực tiếp Ca giao hàng qua dropdown trên bảng; hệ thống tự động cập nhật KPI và biểu đồ.*")

    if "ord_final_df" not in st.session_state or st.session_state["ord_final_df"].empty:
        st.warning("⚠️ Chưa tìm thấy dữ liệu Đơn hàng. Vui lòng hoàn tất **Bước 4: Khai báo Đơn hàng** trước!")
        return

    df_orders = st.session_state["ord_final_df"].copy()
    df_orders["TOTAL_VOLUME_M3"] = df_orders["TOTAL_VOLUME_M3"].apply(parse_num)
    df_orders["TOTAL_WEIGHT_KG"] = df_orders["TOTAL_WEIGHT_KG"].apply(parse_num)
    df_orders["QUANTITY"]        = df_orders["QUANTITY"].apply(lambda x: max(1, int(parse_num(x) or 1)))
    df_orders["PROVINCE"]        = df_orders["LOCATION"].apply(detect_province)
    df_orders["SHIFT"]           = df_orders["SHIFT"].apply(normalize_shift)

    # Bộ lọc nhanh theo Ca giao hàng
    selected_shift = st.selectbox(
        "⏰ Lọc nhanh theo Ca giao hàng:",
        options=["Tất cả các ca", *SHIFT_OPTIONS],
        index=0,
        key="solving_filter_shift"
    )
    view_df = df_orders if selected_shift == "Tất cả các ca" else df_orders[df_orders["SHIFT"] == selected_shift].copy()

    if view_df.empty:
        st.info(f"Không có đơn hàng nào thuộc **{selected_shift}**.")
        return

    # 1. Bảng chỉnh sửa trực tiếp Ca giao hàng
    st.divider()
    st.markdown("### 📋 1. Bảng Tổng Hợp & Điều Phối Ca Giao Hàng")

    display_cols = [
        "ORDER_ID", "CUSTOMER_NAME", "LOCATION", "PROVINCE", "SHIFT",
        "PRODUCT_ID", "QUANTITY", "TOTAL_VOLUME_M3", "TOTAL_WEIGHT_KG", "TYPE"
    ]
    locked_cols = [c for c in display_cols if c != "SHIFT"]

    edited_df = st.data_editor(
        view_df[display_cols],
        num_rows="fixed",
        use_container_width=True,
        disabled=locked_cols,
        column_config={
            "ORDER_ID":        st.column_config.TextColumn("Mã Đơn", pinned=True),
            "CUSTOMER_NAME":   st.column_config.TextColumn("Khách Hàng"),
            "LOCATION":        st.column_config.TextColumn("Địa Chỉ Giao"),
            "PROVINCE":        st.column_config.TextColumn("Tỉnh/Thành"),
            "SHIFT":           st.column_config.SelectboxColumn(
                "⏰ Ca Giao (Chọn khung giờ)",
                options=SHIFT_OPTIONS,
                required=True,
                width="medium"
            ),
            "PRODUCT_ID":      st.column_config.TextColumn("Mã SP"),
            "QUANTITY":        st.column_config.NumberColumn("Số Lượng", format="%d"),
            "TOTAL_VOLUME_M3": st.column_config.NumberColumn("Thể Tích (m³)", format="%.4f"),
            "TOTAL_WEIGHT_KG": st.column_config.NumberColumn("Trọng Lượng (kg)", format="%.2f"),
            "TYPE":            st.column_config.TextColumn("Loại Đơn"),
        },
        key="orders_solving_shift_editor"
    )

    # Đồng bộ ngược thay đổi Ca giao hàng vào Session State gốc
    if not edited_df["SHIFT"].equals(view_df["SHIFT"]):
        st.session_state["ord_final_df"].loc[edited_df.index, "SHIFT"] = edited_df["SHIFT"]
        st.rerun()

    # 2. KPI Cards (Tính theo dữ liệu mới nhất sau khi chỉnh Ca)
    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Tổng Số Đơn", f"{len(edited_df):,} đơn")
    k2.metric("Tổng Sản Phẩm", f"{edited_df['QUANTITY'].sum():,} units")
    k3.metric("Tổng Thể Tích", f"{edited_df['TOTAL_VOLUME_M3'].sum():,.2f} m³")
    k4.metric("Tổng Trọng Lượng", f"{edited_df['TOTAL_WEIGHT_KG'].sum():,.1f} kg")

    # 3. Biểu đồ theo SỐ LƯỢNG ĐƠN HÀNG
    st.divider()
    st.markdown("### 📊 2. Phân Bổ Theo Đơn Vị: SỐ LƯỢNG ĐƠN HÀNG")
    c1, c2 = st.columns(2)
    with c1:
        _render_pie(edited_df, "PROVINCE", "Số Lượng Đơn Theo Tỉnh/Thành", palette=px.colors.qualitative.Pastel)
    with c2:
        _render_pie(edited_df, "SHIFT", "Số Lượng Đơn Theo Ca Giao", palette=px.colors.qualitative.Set3)

    # 4. Biểu đồ theo THỂ TÍCH (m³)
    st.divider()
    st.markdown("### 📦 3. Phân Bổ Theo Đơn Vị: THỂ TÍCH (m³)")
    c3, c4 = st.columns(2)
    with c3:
        _render_pie(edited_df, "PROVINCE", "Tổng Thể Tích (m³) Theo Tỉnh/Thành", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Bold)
    with c4:
        _render_pie(edited_df, "SHIFT", "Tổng Thể Tích (m³) Theo Ca Giao", values_col="TOTAL_VOLUME_M3", palette=px.colors.qualitative.Safe)

    # 5. Biểu đồ theo TRỌNG LƯỢNG (kg)
    st.divider()
    st.markdown("### ⚖️ 4. Phân Bổ Theo Đơn Vị: TRỌNG LƯỢNG (kg)")
    c5, c6 = st.columns(2)
    with c5:
        _render_pie(edited_df, "PROVINCE", "Tổng Trọng Lượng (kg) Theo Tỉnh/Thành", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Prism)
    with c6:
        _render_pie(edited_df, "SHIFT", "Tổng Trọng Lượng (kg) Theo Ca Giao", values_col="TOTAL_WEIGHT_KG", palette=px.colors.qualitative.Vivid)
