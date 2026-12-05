# -*- coding: utf-8 -*-
import io
import pandas as pd
import streamlit as st
from rapidfuzz import fuzz
from modules.utils_master import IGNORE_COL, parse_num, validate_id_and_rules

DAYS_SPEC = [
    ("T2", "Thứ 2", ["thứ 2", "thu 2", "t2", "mon"]),
    ("T3", "Thứ 3", ["thứ 3", "thu 3", "t3", "tue"]),
    ("T4", "Thứ 4", ["thứ 4", "thu 4", "t4", "wed"]),
    ("T5", "Thứ 5", ["thứ 5", "thu 5", "t5", "thu"]),
    ("T6", "Thứ 6", ["thứ 6", "thu 6", "t6", "fri"]),
    ("T7", "Thứ 7", ["thứ 7", "thu 7", "t7", "sat"]),
    ("CN", "Chủ Nhật", ["chủ nhật", "chu nhat", "cn", "sun", "thứ 8"])
]
SHIFTS_SPEC = [
    ("CA1", "🌅 Ca 1 (Sớm)",     ["ca 1", "ca1", "ca sớm", "sớm", "early"]),
    ("CA2", "☀️ Ca 2 (Trưa)",    ["ca 2", "ca2", "ca trưa", "trưa", "noon"]),
    ("CA3", "🌤️ Ca 3 (Chiều)",   ["ca 3", "ca3", "ca chiều", "chiều", "afternoon"]),
    ("CA4", "🌆 Ca 4 (Chập tối)", ["ca 4", "ca4", "ca chập tối", "chập tối", "tối", "evening"])
]
TIMELINE_COLS = [f"{d}_{s}" for d, _, _ in DAYS_SPEC for s, _, _ in SHIFTS_SPEC]

BASE_TRAFFIC_FIELDS = {
    "WARD": ["tên phường", "phường", "xã", "phường/xã", "ward", "commune", "địa bàn"],
    "ZONE": ["area", "khu vực", "vùng", "zone", "loại khu vực", "phân vùng"]
}
ZONE_OPTIONS = ["🏙️ Đô thị lõi", "🛣️ Gần trục đường lớn", "🏘️ Đô thị vệ tinh", "🌾 Ngoại thành"]

# ============================================================================
# 🛠️ 1. HÀM XỬ LÝ MA TRẬN TẮC ĐƯỜNG & VẬN TỐC
# ============================================================================
def _parse_traffic_excel(uploaded_file) -> pd.DataFrame:
    """Đọc file Excel ma trận ngang 2 tầng tiêu đề (Thứ × Ca) hoặc 1 tầng chuẩn."""
    xl = pd.ExcelFile(uploaded_file)
    sheet = "DIM_AREA" if "DIM_AREA" in xl.sheet_names else xl.sheet_names[0]
    preview = pd.read_excel(xl, sheet_name=sheet, header=None, nrows=3)
    if len(preview) < 2:
        return pd.read_excel(xl, sheet_name=sheet)

    r0 = " ".join(preview.iloc[0].dropna().astype(str)).lower()
    r1 = " ".join(preview.iloc[1].dropna().astype(str)).lower()
    if not (("thứ" in r0 or "thu" in r0) and ("ca 1" in r1 or "ca 2" in r1)):
        return pd.read_excel(xl, sheet_name=sheet)

    raw = pd.read_excel(xl, sheet_name=sheet, header=None)
    top_h = raw.iloc[0].ffill().fillna("").astype(str).str.strip()
    sub_h = raw.iloc[1].fillna("").astype(str).str.strip()
    body = raw.iloc[2:].copy().reset_index(drop=True)

    body.columns = [
        (sub_h[i] or top_h[i] or f"COL_{i}")
        if not any(k in top_h[i].lower() for k in ["thứ", "thu", "chủ nhật", "cn"])
        else f"{top_h[i]} - {sub_h[i]}"
        for i in range(len(sub_h))
    ]
    return body.dropna(how="all").reset_index(drop=True)

def _normalize_zone(z_raw: str) -> str:
    z = str(z_raw or "").lower()
    if any(k in z for k in ["trục", "lớn", "quốc lộ", "vành đai"]):
        return "🛣️ Gần trục đường lớn"
    if any(k in z for k in ["vệ tinh", "đô thị mới"]):
        return "🏘️ Đô thị vệ tinh"
    if any(k in z for k in ["ngoại thành", "ngoại ô", "huyện"]):
        return "🌾 Ngoại thành"
    return "🏙️ Đô thị lõi"

def _auto_match_timeline(columns) -> dict:
    mapping = {}
    for d_code, d_name, d_kws in DAYS_SPEC:
        for s_code, _, s_kws in SHIFTS_SPEC:
            t_key = f"{d_code}_{s_code}"
            best_col, best_score = None, 0
            for col in columns:
                c_low = str(col).lower()
                if c_low == t_key.lower():
                    best_col = str(col)
                    break
                if any(dk in c_low for dk in d_kws) and any(sk in c_low for sk in s_kws):
                    score = fuzz.token_set_ratio(c_low, f"{d_name} {s_code}".lower())
                    if score > best_score:
                        best_score, best_col = score, str(col)
            mapping[t_key] = best_col
    return mapping

def _process_traffic_row(rec: dict) -> dict:
    out = {
        "WARD": str(rec.get("WARD") or "").strip(),
        "ZONE": _normalize_zone(rec.get("ZONE"))
    }
    for col in TIMELINE_COLS:
        out[col] = round(max(1.0, parse_num(rec.get(col)) or 1.0), 2)
    return out

def _validate_traffic_rules(row) -> list[str]:
    return ["Có hệ số < 1.0"] if any(row.get(c, 0) < 1.0 for c in TIMELINE_COLS) else []

def _suggest_zone_speeds(weight_kg: float) -> tuple:
    if weight_kg >= 2000:
        return (45.0, 35.0, 50.0, 55.0)
    if weight_kg >= 500:
        return (40.0, 30.0, 45.0, 50.0)
    return (30.0, 25.0, 35.0, 40.0)

def _build_multiheader_excel(df: pd.DataFrame, multi_tuples: list, sheet_name: str) -> bytes:
    """Xuất file Excel tiêu đề 2 tầng trực tiếp trên RAM."""
    export_df = df.copy()
    export_df.columns = pd.MultiIndex.from_tuples(multi_tuples)
    buf = io.BytesIO()
    with pd.ExcelWriter(buf, engine="openpyxl") as writer:
        export_df.to_excel(writer, sheet_name=sheet_name)
    return buf.getvalue()

# ============================================================================
# 🖥️ 2. GIAO DIỆN PRE-ROUTING (ĐÃ TINH GỌN, KHÔNG KHUNG THỜI GIAN)
# ============================================================================
def render_pre_routing_tab():
    st.header("⚙️ Quy Định Vận Tải & Tham Số Đầu Vào (Pre-Routing)")
    st.caption("🛠️ *Thiết lập ràng buộc lấp đầy xe, ma trận hệ số tắc đường theo phường và vận tốc cơ sở theo khu vực.*")
    st.divider()

    # 1. Đặc thù hàng hóa (Cube Out / Weight Out)
    st.markdown("### 📦 1. Đặc Thù Hàng Hóa (Ràng buộc lấp đầy xe)")
    constraint_mode = st.selectbox(
        "Phương thức ưu tiên lấp đầy phương tiện:",
        options=["Cube Out (Thể tích m³)", "Weight Out (Trọng tải kg)"],
        help="Cube Out: Ưu tiên lấp đầy thể tích trước. Weight Out: Ưu tiên lấp đầy trọng tải trước.",
        key="cfg_constraint_mode"
    )
    st.divider()

    # 2. Ma trận hệ số tắc đường theo Phường (7 Ngày × 4 Khung)
    st.markdown("### 🚦 2. Ma Trận Hệ Số Tắc Đường Theo Phường (7 Ngày × 4 Khung)")
    st.caption("📍 *Mỗi phường là 1 hàng ngang, trải dài qua 28 cột từ Thứ 2 đến Chủ Nhật.*")

    base_patterns = [[2.2, 1.6, 1.5, 1.8], [4.0, 2.8, 2.4, 3.2], [1.4, 1.15, 1.25, 1.5], [1.15, 1.05, 1.1, 1.2]]
    seed_data = {
        "WARD": ["Hoàn Kiếm", "Vĩnh Tuy", "Dương Nội", "Đông Anh"],
        "ZONE": ["🏙️ Đô thị lõi", "🛣️ Gần trục đường lớn", "🏘️ Đô thị vệ tinh", "🌾 Ngoại thành"],
    }
    for d_idx, (d_code, _, _) in enumerate(DAYS_SPEC):
        decay = 1.0 if d_idx == 0 else (0.85 if d_idx == 6 else 0.90)
        for s_idx, (s_code, _, _) in enumerate(SHIFTS_SPEC):
            seed_data[f"{d_code}_{s_code}"] = [round(max(1.0, base_patterns[w][s_idx] * decay), 2) for w in range(4)]

    mode = st.radio(
        "Phương thức nhập Ma trận tắc đường:",
        ["📂 Upload file Excel/CSV/JSON", "✍️ Nhập trực tiếp (Data Editor)"],
        horizontal=True,
        key="traffic_input_mode"
    )

    raw_df = None
    if mode == "✍️ Nhập trực tiếp (Data Editor)":
        col_cfg = {
            "WARD": st.column_config.TextColumn("📍 Tên Phường", required=True, pinned=True),
            "ZONE": st.column_config.SelectboxColumn("🗺️ Khu vực", options=ZONE_OPTIONS, required=True, pinned=True),
        }
        for d_code, _, _ in DAYS_SPEC:
            for s_code, _, _ in SHIFTS_SPEC:
                col_cfg[f"{d_code}_{s_code}"] = st.column_config.NumberColumn(
                    f"{d_code} | Ca {s_code[-1]}", min_value=1.0, max_value=10.0, step=0.05, format="%.2f"
                )
        raw_df = st.data_editor(pd.DataFrame(seed_data), num_rows="dynamic", column_config=col_cfg, key="traffic_editor_horiz")
    else:
        uploaded = st.file_uploader("Chọn file ma trận tắc đường (xlsx, xls, csv, json)", type=["xlsx", "xls", "csv", "json"], key="traffic_upload_horiz")
        if uploaded is not None:
            try:
                name = uploaded.name.lower()
                raw_df = pd.read_csv(uploaded) if name.endswith(".csv") else (pd.read_json(uploaded) if name.endswith(".json") else _parse_traffic_excel(uploaded))
                st.caption(f"📄 Tìm thấy `{len(raw_df)}` phường và `{len(raw_df.columns)}` cột dữ liệu.")
            except Exception as e:
                st.error(f"❌ Lỗi đọc file: {e}")

    # Ánh xạ cột & Xử lý Ma trận tắc đường
    if raw_df is not None and not raw_df.empty:
        st.divider()
        st.markdown("#### 🔍 Quét & Ánh Xạ Cột Ma Trận Ngang")
        input_cols = [IGNORE_COL] + [str(c) for c in raw_df.columns]
        chosen_base_map = {}

        c_map1, c_map2 = st.columns(2)
        for idx, (target, aliases) in enumerate(BASE_TRAFFIC_FIELDS.items()):
            best_col, best_score = IGNORE_COL, 0
            for col in raw_df.columns:
                score = max(fuzz.token_set_ratio(str(col).lower(), a.lower()) for a in aliases + [target])
                if score > best_score and score > 40:
                    best_score, best_col = score, str(col)
            with (c_map1 if idx == 0 else c_map2):
                label = "📍 Cột Tên Phường (`WARD`):" if target == "WARD" else "🗺️ Cột Khu Vực (`ZONE / Area`):"
                chosen_base_map[target] = st.selectbox(label, input_cols, index=input_cols.index(best_col), key=f"map_tf_base_{target}")

        auto_tl = _auto_match_timeline(raw_df.columns)
        matched_cnt = sum(1 for v in auto_tl.values() if v is not None)
        st.caption(f"🎯 Tự động khớp **{matched_cnt}/28** cột (`Thứ 2 Ca 1` → `Chủ Nhật Ca 4`).")

        with st.expander("🛠️ Kiểm tra / Tùy chỉnh chi tiết ánh xạ 28 cột", expanded=(matched_cnt < 28)):
            chosen_tl_map = {}
            for d_code, d_name, _ in DAYS_SPEC:
                st.markdown(f"**📅 {d_name}**")
                cols_ui = st.columns(4)
                for s_idx, (s_code, s_label, _) in enumerate(SHIFTS_SPEC):
                    t_key = f"{d_code}_{s_code}"
                    det = auto_tl.get(t_key)
                    with cols_ui[s_idx]:
                        chosen_tl_map[t_key] = st.selectbox(s_label, input_cols, index=input_cols.index(det) if det in input_cols else 0, key=f"map_tl_{t_key}")

        if st.button("🚀 Quét & Tổng Hợp Ma Trận Tắc Đường", type="primary", key="btn_process_traffic_horiz"):
            rows = []
            for _, row in raw_df.iterrows():
                rec = {f: row[m] if (m != IGNORE_COL and m in raw_df.columns) else None for f, m in chosen_base_map.items()}
                rec.update({k: row[m] if (m != IGNORE_COL and m in raw_df.columns) else 1.0 for k, m in chosen_tl_map.items()})
                rows.append(_process_traffic_row(rec))
            st.session_state["traffic_final_df"] = validate_id_and_rules(pd.DataFrame(rows), "WARD", _validate_traffic_rules)

    # Bảng kết quả Ma trận tắc đường & Nút tải Excel
    edited_tf_df = pd.DataFrame()
    if "traffic_final_df" in st.session_state and not st.session_state["traffic_final_df"].empty:
        df_tf = st.session_state["traffic_final_df"]
        if any(c not in df_tf.columns for c in TIMELINE_COLS):
            del st.session_state["traffic_final_df"]
            st.rerun()

        st.markdown("#### 📊 Bảng Tổng Hợp Ma Trận Tắc Đường Đã Chuẩn Hóa")
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("📍 Tổng Số Phường", f"{len(df_tf)} phường")
        k2.metric("🗺️ Nhóm Khu Vực", f"{df_tf['ZONE'].nunique()} khu vực")
        k3.metric("🔥 Hệ Số Cao Nhất", f"{df_tf[TIMELINE_COLS].max().max():.2f}x")
        k4.metric("⚖️ Hệ Số Trung Bình", f"{df_tf[TIMELINE_COLS].mean().mean():.2f}x")

        zone_filter = st.multiselect("🔎 Lọc theo Khu vực:", ZONE_OPTIONS, default=ZONE_OPTIONS, key="filter_zone_tf")
        df_view = df_tf[df_tf["ZONE"].isin(zone_filter)] if zone_filter else df_tf

        disp_cfg = {
            "WARD": st.column_config.TextColumn("📍 Tên Phường", pinned=True),
            "ZONE": st.column_config.SelectboxColumn("🗺️ Khu Vực", options=ZONE_OPTIONS, pinned=True),
            "KIỂM_TRA": st.column_config.TextColumn("🛡️ Trạng Thái")
        }
        for d_code, _, _ in DAYS_SPEC:
            for s_code, _, _ in SHIFTS_SPEC:
                disp_cfg[f"{d_code}_{s_code}"] = st.column_config.NumberColumn(f"{d_code} | Ca {s_code[-1]}", format="%.2f")

        edited_tf_df = st.data_editor(
            df_view, num_rows="dynamic", use_container_width=True,
            column_config=disp_cfg, column_order=["WARD", "ZONE", *TIMELINE_COLS, "KIỂM_TRA"],
            key="traffic_final_editor_horiz"
        )

        # Xuất Excel DIM_TRAFFIC_FACTOR.xlsx trực tiếp trên RAM
        clean_tf = edited_tf_df.drop(columns=["KIỂM_TRA"], errors="ignore").copy()
        clean_tf["ZONE"] = clean_tf["ZONE"].str.replace(r"^[^\wÀ-ỹ]+\s*", "", regex=True)
        tf_export = pd.DataFrame({
            ("", "STT"): range(1, len(clean_tf) + 1),
            ("", "Tên Phường"): clean_tf["WARD"].values,
            ("", "Area"): clean_tf["ZONE"].values,
            **{(d_name, f"Ca {s_code[-1]}"): clean_tf[f"{d_code}_{s_code}"].values for d_code, d_name, _ in DAYS_SPEC for s_code, _, _ in SHIFTS_SPEC}
        })
        tf_tuples = [("", "STT"), ("", "Tên Phường"), ("", "Area")] + [(d_name, f"Ca {s_code[-1]}") for _, d_name, _ in DAYS_SPEC for s_code, _, _ in SHIFTS_SPEC]

        st.download_button(
            label="⬇️ Tải Ma Trận Tắc Đường Excel (DIM_TRAFFIC_FACTOR.xlsx)",
            data=_build_multiheader_excel(tf_export, tf_tuples, "DIM_AREA"),
            file_name="DIM_TRAFFIC_FACTOR.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            key="dl_dim_traffic_horiz"
        )

    st.divider()

    # 3. Ma trận vận tốc cơ sở theo Loại xe × Khu vực
    st.markdown("### 🏎️ 3. Ma Trận Vận Tốc Cơ Sở Theo Loại Xe & Khu Vực")
    st.caption("🚚 *Đồng bộ danh sách xe từ Bước 1 (Fleet Master) — đơn vị: **km/h**.*")

    if "fleet_final_df" in st.session_state and not st.session_state["fleet_final_df"].empty:
        pool_df = st.session_state["fleet_final_df"].copy()
        st.success(f"✅ Đã đồng bộ **{len(pool_df)} xe** từ hạm đội xe Bước 1.")
    else:
        st.warning("⚠️ Chưa có dữ liệu hạm đội xe từ Bước 1. Đang dùng danh sách xe mẫu.")
        pool_df = pd.DataFrame({
            "ID_VEHICLE":    ["VH02", "VH03", "VH05", "VH09"],
            "TRUCK":         ["Xe 3 Tấn", "Xe 2.5 Tấn", "Xe 800 Kg", "Xe Van 100 Kg"],
            "MAX_WEIGHT_KG": [3000.0, 2500.0, 800.0, 100.0],
            "MAX_VOLUME_M3": [20.0, 15.0, 5.0, 1.0]
        })

    speed_rows = []
    for _, row in pool_df.iterrows():
        vid = str(row.get("ID_VEHICLE") or "").strip()
        if not vid:
            continue
        w_kg, v_m3 = parse_num(row.get("MAX_WEIGHT_KG")), parse_num(row.get("MAX_VOLUME_M3"))
        s_core, s_art, s_sat, s_sub = _suggest_zone_speeds(w_kg)
        speed_rows.append({
            "ID_VEHICLE": vid, "TRUCK": str(row.get("TRUCK") or "Xe tải tiêu chuẩn").strip(),
            "MAX_WEIGHT_KG": w_kg, "MAX_VOLUME_M3": v_m3,
            "SPD_CORE": s_core, "SPD_ARTERIAL": s_art, "SPD_SATELLITE": s_sat, "SPD_SUBURBAN": s_sub
        })

    edited_speed_df = st.data_editor(
        pd.DataFrame(speed_rows),
        num_rows="fixed",
        use_container_width=True,
        disabled=["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3"],
        column_config={
            "ID_VEHICLE":    st.column_config.TextColumn("🆔 Mã Xe", pinned=True),
            "TRUCK":         st.column_config.TextColumn("🚚 Loại Xe", pinned=True),
            "MAX_WEIGHT_KG": st.column_config.NumberColumn("⚖️ Trọng Tải (kg)", format="%.0f"),
            "MAX_VOLUME_M3": st.column_config.NumberColumn("📦 Thể Tích (m³)", format="%.1f"),
            "SPD_CORE":      st.column_config.NumberColumn("🏙️ Đô thị lõi (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
            "SPD_ARTERIAL":  st.column_config.NumberColumn("🛣️ Gần trục đường lớn (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
            "SPD_SATELLITE": st.column_config.NumberColumn("🏘️ Đô thị vệ tinh (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
            "SPD_SUBURBAN":  st.column_config.NumberColumn("🌾 Ngoại thành (km/h)", min_value=5.0, max_value=120.0, step=1.0, format="%.0f", required=True),
        },
        key="fleet_zone_speed_matrix_editor"
    )

    # Xuất Excel DIM_VEHICLE_SPEED.xlsx trực tiếp trên RAM
    spd_tuples = [
        ("", "ID_VEHICLE"), ("", "TRUCK"), ("", "MAX_WEIGHT_KG"), ("", "MAX_VOLUME_M3"),
        ("Vận tốc cơ sở", "Đô thị lõi"), ("Vận tốc cơ sở", "Gần trục đường lớn"),
        ("Vận tốc cơ sở", "Đô thị vệ tinh"), ("Vận tốc cơ sở", "Ngoại thành"),
    ]
    st.download_button(
        label="⬇️ Tải Ma Trận Vận Tốc Cơ Sở Excel (DIM_VEHICLE_SPEED.xlsx)",
        data=_build_multiheader_excel(edited_speed_df, spd_tuples, "DIM_VEHICLE_SPEED"),
        file_name="DIM_VEHICLE_SPEED.xlsx",
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key="dl_dim_vehicle_speed_matrix"
    )

    # Lưu cấu hình vào Session State
    export_records = []
    if not edited_tf_df.empty:
        clean_rec_df = edited_tf_df.drop(columns=["KIỂM_TRA"], errors="ignore").copy()
        clean_rec_df["ZONE"] = clean_rec_df["ZONE"].str.replace(r"^[^\wÀ-ỹ]+\s*", "", regex=True)
        export_records = clean_rec_df.to_dict(orient="records")

    st.session_state["pre_routing_config"] = {
        "constraint_mode": constraint_mode,
        "traffic_matrix": export_records,
        "fleet_speed_matrix": edited_speed_df.to_dict(orient="records") if not edited_speed_df.empty else []
    }
    st.success("✅ Toàn bộ cấu hình Pre-Routing, Ma trận tắc đường & Ma trận vận tốc theo khu vực đã được lưu!")
