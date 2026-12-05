# -*- coding: utf-8 -*-
import os
import sys
import io
import pandas as pd
import streamlit as st

# Đảm bảo Python luôn nhận diện đúng thư mục gốc của repo trên Streamlit Cloud
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules1.fleet_master import render_fleet_input_section
from modules1.warehouse_master import render_warehouse_input_section
from modules1.product_master import render_product_input_section
from modules1.orders_master import render_orders_input_section

# ============================================================================
# ⚙️ CẤU HÌNH TRANG & SESSION STATE
# ============================================================================
st.set_page_config(
    page_title="Smart Logistics - Master Data Hub",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)

MODULES_META = [
    ("fleet_final_df", "🚚 1. Hạm đội xe", "DIM_VEHICLE"),
    ("wh_final_df",    "🏭 2. Kho bãi",    "DIM_WAREHOUSE"),
    ("prod_final_df",  "📦 3. Sản phẩm",   "DIM_PRODUCT"),
    ("ord_final_df",   "🧾 4. Đơn hàng",   "DIM_ORDERS"),
]

# ============================================================================
# 🧭 SIDEBAR: ĐIỀU HƯỚNG & GIÁM SÁT TIẾN ĐỘ CHUẨN HÓA
# ============================================================================
def render_sidebar():
    with st.sidebar:
        st.title("🚛 Smart Logistics")
        st.caption("Hệ thống chuẩn hóa Master Data & Tối ưu vận tải")
        st.divider()

        st.markdown("### 📊 Trạng thái dữ liệu")
        ready_count = 0
        for state_key, label, _ in MODULES_META:
            df = st.session_state.get(state_key)
            if df is not None and not df.empty:
                valid_rows = (df["KIỂM_TRA"] == "✅ Hợp lệ").sum() if "KIỂM_TRA" in df.columns else len(df)
                st.success(f"**{label}**: {valid_rows}/{len(df)} dòng hợp lệ")
                ready_count += 1
            else:
                st.info(f"**{label}**: Chưa có dữ liệu")

        st.progress(ready_count / len(MODULES_META))
        st.divider()

        # Nút xuất gói dữ liệu tổng hợp (Master Excel Workbook)
        if ready_count > 0:
            st.markdown("### 📦 Xuất dữ liệu tổng hợp")
            master_buffer = io.BytesIO()
            with pd.ExcelWriter(master_buffer, engine="openpyxl") as writer:
                for state_key, _, sheet_name in MODULES_META:
                    df = st.session_state.get(state_key)
                    if df is not None and not df.empty:
                        clean_df = df.drop(columns=["KIỂM_TRA", "TRẠNG_THÁI_GEOCODE"], errors="ignore")
                        clean_df.to_excel(writer, sheet_name=sheet_name, index=False)

            st.download_button(
                label="⬇️ Tải Toàn Bộ Master Data (.xlsx)",
                data=master_buffer.getvalue(),
                file_name="LOGISTICS_MASTER_DATA.xlsx",
                mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                use_container_width=True,
                type="primary"
            )

        st.divider()
        if st.button("🗑️ Xóa toàn bộ phiên làm việc", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

# ============================================================================
# 🖥️ GIAO DIỆN CHÍNH (MAIN WORKSPACE)
# ============================================================================
def main():
    render_sidebar()

    st.title("🌐 Trung Tâm Chuẩn Hóa Dữ Liệu Logistics (Master Data Hub)")
    st.markdown(
        "Quy trình chuẩn hóa dữ liệu đầu vào theo thứ tự khuyến nghị: "
        "**1. Hạm đội xe** ➔ **2. Kho bãi** ➔ **3. Sản phẩm** ➔ **4. Đơn hàng**."
    )

    tab1, tab2, tab3, tab4 = st.tabs([
        "🚚 1. Hạm đội xe (Fleet)",
        "🏭 2. Kho bãi (Warehouse)",
        "📦 3. Sản phẩm (Product)",
        "🧾 4. Đơn hàng (Orders)"
    ])

    with tab1:
        render_fleet_input_section()

    with tab2:
        render_warehouse_input_section()

    with tab3:
        render_product_input_section()

    with tab4:
        render_orders_input_section()

if __name__ == "__main__":
    main()
