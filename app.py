# -*- coding: utf-8 -*-
import os
import sys
import io
import pandas as pd
import streamlit as st

# Đảm bảo Python luôn nhận diện đúng thư mục gốc của repo trên Streamlit Cloud
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from modules.fleet_master import render_fleet_input_section
from modules.warehouse_master import render_warehouse_input_section
from modules.product_master import render_product_input_section
from modules.orders_master import render_orders_input_section

# ============================================================================
# ⚙️ CẤU HÌNH TRANG & METADATA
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
# 🧭 SIDEBAR: GIÁM SÁT TIẾN ĐỘ & XUẤT FILE EXCEL TỔNG HỢP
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

    st.title("🌐 Trung Tâm Chuẩn Hóa Dữ Liệu Logistics")
    st.caption("Hoàn tất khai báo 4 nhóm dữ liệu đầu vào theo thứ tự từ trên xuống dưới.")

    # Tạo 1 Tab chính duy nhất (sẵn sàng để sau này cậu thêm Tab 2: Tối ưu tuyến đường...)
    (tab_input,) = st.tabs(["📥 Khai báo dữ liệu đầu vào"])

    with tab_input:
        with st.expander("🚚 BƯỚC 1: KHAI BÁO HẠM ĐỘI XE (FLEET MASTER DATA)", expanded=True):
            render_fleet_input_section()

        with st.expander("🏭 BƯỚC 2: KHAI BÁO KHO BÃI & TỌA ĐỘ (WAREHOUSE MASTER DATA)", expanded=True):
            render_warehouse_input_section()

        with st.expander("📦 BƯỚC 3: KHAI BÁO DANH MỤC SẢN PHẨM (PRODUCT MASTER DATA)", expanded=True):
            render_product_input_section()

        with st.expander("🧾 BƯỚC 4: KHAI BÁO DANH SÁCH ĐƠN HÀNG (ORDERS MASTER DATA)", expanded=True):
            render_orders_input_section()

if __name__ == "__main__":
    main()
