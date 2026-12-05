# -*- coding: utf-8 -*-
import io
import pandas as pd
import streamlit as st
from rapidfuzz import fuzz

IGNORE_COL = "-- Bỏ qua / Không sử dụng --"

def parse_num(val) -> float:
    """Chuyển đổi chuỗi/số bất kỳ sang float an toàn."""
    if pd.isna(val) or val is None or str(val).strip() == "":
        return 0.0
    try:
        cleaned = pd.Series([str(val)]).str.replace(r"[^\d.-]", "", regex=True).iloc[0]
        return float(cleaned) if cleaned else 0.0
    except Exception:
        return 0.0

def validate_id_and_rules(df: pd.DataFrame, id_col: str, extra_rules_fn=None) -> pd.DataFrame:
    """Kiểm tra trùng/thiếu ID chuẩn chung và chạy thêm các rule riêng của từng module."""
    out = df.copy()
    dup_id = out[id_col].astype(str).duplicated(keep=False)
    msgs = []

    for i, row in out.iterrows():
        errs = []
        val_id = str(row.get(id_col, "")).strip()
        if not val_id:
            errs.append(f"Thiếu {id_col}")
        elif dup_id.iloc[i]:
            errs.append(f"Trùng {id_col}")

        if extra_rules_fn:
            errs.extend(extra_rules_fn(row))

        msgs.append("❌ " + "; ".join(errs) if errs else "✅ Hợp lệ")

    out["KIỂM_TRA"] = msgs
    return out

def render_data_source_ui(entity_label: str, seed_df: pd.DataFrame, key_prefix: str, col_config: dict = None) -> pd.DataFrame | None:
    """Giao diện chọn nguồn dữ liệu (Nhập tay hoặc Upload file) dùng chung."""
    mode = st.radio(
        f"Phương thức nhập dữ liệu {entity_label}:",
        ["✍️ Nhập trực tiếp (Data Editor)", "📂 Upload file Excel/CSV/JSON"],
        horizontal=True,
        key=f"{key_prefix}_input_mode"
    )

    if mode == "✍️ Nhập trực tiếp (Data Editor)":
        st.markdown(f"##### 📝 Chỉnh sửa bảng {entity_label.lower()} trực tiếp:")
        return st.data_editor(
            seed_df,
            num_rows="dynamic",
            column_config=col_config or {},
            key=f"{key_prefix}_editor"
        )

    st.markdown(f"##### 📂 Upload file {entity_label.lower()} từ máy tính:")
    uploaded_file = st.file_uploader(
        f"Chọn file {entity_label.lower()} (xlsx, xls, csv, json)",
        type=["xlsx", "xls", "csv", "json"],
        key=f"{key_prefix}_upload"
    )
    if uploaded_file is None:
        return None

    try:
        name = uploaded_file.name.lower()
        if name.endswith(".csv"):
            df = pd.read_csv(uploaded_file)
        elif name.endswith(".json"):
            df = pd.read_json(uploaded_file)
        else:
            df = pd.read_excel(uploaded_file)
        st.caption(f"📄 Tìm thấy `{len(df)}` dòng dữ liệu từ file.")
        return df
    except Exception as e:
        st.error(f"❌ Lỗi đọc file: {e}")
        return None

def render_semantic_mapping(raw_df: pd.DataFrame, field_aliases: dict, key_prefix: str, num_cols: int = 3) -> dict:
    """Tự động ghép cột bằng RapidFuzz và render UI Selectbox."""
    input_cols = [IGNORE_COL] + [str(c) for c in raw_df.columns]
    chosen_mapping = {}
    cols_ui = st.columns(num_cols)

    for i, (target_field, aliases) in enumerate(field_aliases.items()):
        best_match, best_score = IGNORE_COL, 0
        for col in raw_df.columns:
            score = max(fuzz.token_set_ratio(str(col).lower(), a.lower()) for a in aliases + [target_field])
            if score > best_score and score > 40:
                best_score, best_match = score, str(col)

        with cols_ui[i % num_cols]:
            chosen_mapping[target_field] = st.selectbox(
                f"Cột chuẩn `{target_field}` gán từ:",
                options=input_cols,
                index=input_cols.index(best_match) if best_match in input_cols else 0,
                key=f"map_{key_prefix}_{target_field}"
            )
    return chosen_mapping

def extract_mapped_records(raw_df: pd.DataFrame, chosen_mapping: dict) -> list[dict]:
    """Trích xuất từng dòng dữ liệu theo mapping đã chọn."""
    records = []
    for _, row in raw_df.iterrows():
        rec = {
            target: row[mapped] if (mapped != IGNORE_COL and mapped in raw_df.columns) else None
            for target, mapped in chosen_mapping.items()
        }
        records.append(rec)
    return records

def render_export_excel_button(df: pd.DataFrame, filename: str, sheet_name: str, drop_cols: list = None, export_cols: list = None, key: str = ""):
    """Xuất DataFrame ra file Excel trực tiếp trên RAM (BytesIO) và tạo nút tải."""
    clean_df = df.copy()
    if drop_cols:
        clean_df = clean_df.drop(columns=drop_cols, errors="ignore")
    if export_cols:
        clean_df = clean_df.reindex(columns=export_cols)

    buffer = io.BytesIO()
    with pd.ExcelWriter(buffer, engine="openpyxl") as writer:
        clean_df.to_excel(writer, sheet_name=sheet_name, index=False)

    st.download_button(
        label=f"⬇️ Tải file chốt {filename}",
        data=buffer.getvalue(),
        file_name=filename,
        mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
        key=key
    )
    st.success(f"✅ Dữ liệu đã sẵn sàng xuất ra file `{filename}`!")
