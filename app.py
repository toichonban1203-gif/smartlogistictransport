# -*- coding: utf-8 -*-
import os
import sys
import io
import pandas as pd
import streamlit as st

# Đảm bảo Python luôn nhận diện đúng thư mục gốc của repo trên Streamlit Cloud
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Import từ thư mục modules (Master Data)
from modules.fleet_master import render_fleet_input_section
from modules.warehouse_master import render_warehouse_input_section
from modules.product_master import render_product_input_section
from modules.orders_master import render_orders_input_section

# Import từ thư mục modules2 (Orders Solving & Pre-Routing)
from modules2.orders_solving import render_orders_solving_tab
from modules2.pre_routing import render_pre_routing_tab

# Import từ thư mục modules3 (OSRM + OR-Tools Routing Engine)
from modules3.routing_engine import render_routing_engine_tab

# ============================================================================
# ⚙️ CẤU HÌNH TRANG & METADATA HỆ THỐNG
# ============================================================================
st.set_page_config(
    page_title="Smart Logistics - Transportation Hub",
    page_icon="🚛",
    layout="wide",
    initial_sidebar_state="expanded"
)

MASTER_MODULES = [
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
        st.caption("Hệ thống chuẩn hóa dữ liệu & Tối ưu vận tải")
        st.divider()

        # 1. Trạng thái dữ liệu nền (modules)
        st.markdown("### 📊 1. Dữ liệu đầu vào")
        ready_count = 0
        for state_key, label, _ in MASTER_MODULES:
            df = st.session_state.get(state_key)
            if df is not None and not df.empty:
                valid_rows = (df["KIỂM_TRA"] == "✅ Hợp lệ").sum() if "KIỂM_TRA" in df.columns else len(df)
                st.success(f"**{label}**: {valid_rows}/{len(df)} hợp lệ")
                ready_count += 1
            else:
                st.info(f"**{label}**: Chưa có dữ liệu")

        # 2. Trạng thái tham số định tuyến (modules2)
        st.markdown("### ⚙️ 2. Tham số Pre-Routing")
        pr_cfg = st.session_state.get("pre_routing_config")
        tf_df = st.session_state.get("traffic_final_df")
        if pr_cfg:
            tf_cnt = len(tf_df) if (tf_df is not None and not tf_df.empty) else 0
            st.success(f"**Cấu hình vận tải**: Đã lưu ({tf_cnt} phường)")
        else:
            st.info("**Cấu hình vận tải**: Chưa thiết lập")

        # 3. Trạng thái tối ưu định tuyến (modules3)
        st.markdown("### 🚛 3. Kết quả định tuyến")
        m3_view = st.session_state.get("m3_view")
        if m3_view and m3_view.get("res", {}).get("ok"):
            num_routes = len(m3_view["res"].get("routes", []))
            st.success(f"**Lộ trình OR-Tools**: {num_routes} tuyến đã tối ưu")
        else:
            st.info("**Lộ trình OR-Tools**: Chưa chạy")

        total_steps = len(MASTER_MODULES) + 2
        current_progress = (
            ready_count
            + (1 if pr_cfg else 0)
            + (1 if (m3_view and m3_view.get("res", {}).get("ok")) else 0)
        ) / total_steps
        st.progress(current_progress)
        st.divider()

        # Nút xuất file Excel tổng hợp Master Data
        if ready_count > 0:
            st.markdown("### 📦 Xuất dữ liệu tổng hợp")
            master_buffer = io.BytesIO()
            with pd.ExcelWriter(master_buffer, engine="openpyxl") as writer:
                for state_key, _, sheet_name in MASTER_MODULES:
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
        if st.button("🗑️ Xóa toàn bộ phiên & dọn RAM", use_container_width=True):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.cache_data.clear()  # Giải phóng toàn bộ cache OSRM & OR-Tools trên RAM
            st.rerun()

# ============================================================================
# 🖥️ GIAO DIỆN CHÍNH (MAIN WORKSPACE)
# ============================================================================
def main():
    render_sidebar()

    st.title("🌐 Hệ Thống Quản Trị & Tối Ưu Vận Tải Thông Minh")
    st.caption("Khai báo dữ liệu nền (Tab 1) ➔ Phân tích nhu cầu & cấu hình tắc đường (Tab 2) ➔ Chạy tối ưu định tuyến OSRM + OR-Tools (Tab 3).")

    tab_input, tab_prerouting, tab_routing = st.tabs([
        "📥 Tab 1: Khai báo dữ liệu đầu vào",
        "🧩 Tab 2: Phân tích đơn hàng & Pre-Routing",
        "🚛 Tab 3: Tối ưu định tuyến (OR-Tools)"
    ])

    # TAB 1: GỘP TOÀN BỘ 4 BƯỚC MASTER DATA (từ modules)
    with tab_input:
        with st.expander("🚚 BƯỚC 1: KHAI BÁO HẠM ĐỘI XE (FLEET MASTER DATA)", expanded=True):
            render_fleet_input_section()

        with st.expander("🏭 BƯỚC 2: KHAI BÁO KHO BÃI & TỌA ĐỘ (WAREHOUSE MASTER DATA)", expanded=True):
            render_warehouse_input_section()

        with st.expander("📦 BƯỚC 3: KHAI BÁO DANH MỤC SẢN PHẨM (PRODUCT MASTER DATA)", expanded=True):
            render_product_input_section()

        with st.expander("🧾 BƯỚC 4: KHAI BÁO DANH SÁCH ĐƠN HÀNG (ORDERS MASTER DATA)", expanded=True):
            render_orders_input_section()

    # TAB 2: PHÂN TÍCH ĐƠN HÀNG & CẤU HÌNH PRE-ROUTING (từ modules2)
    with tab_prerouting:
        with st.expander("📊 PHẦN 1: PHÂN TÍCH CƠ CẤU ĐƠN HÀNG (ORDERS SOLVING)", expanded=True):
            render_orders_solving_tab()

        with st.expander("⚙️ PHẦN 2: QUY ĐỊNH VẬN TẢI, TẮC ĐƯỜNG & VẬN TỐC (PRE-ROUTING)", expanded=True):
            render_pre_routing_tab()

    # TAB 3: TỐI ƯU ĐỊNH TUYẾN OSRM + OR-TOOLS (từ modules3)
    with tab_routing:
        render_routing_engine_tab()

if __name__ == "__main__":
    main()
