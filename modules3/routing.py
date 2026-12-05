# -*- coding: utf-8 -*-
import io
import requests
import pandas as pd
import streamlit as st
from ortools.constraint_solver import routing_enums_pb2, pywrapcp
from modules.utils_master import parse_num

OSRM_TABLE_URL = "http://router.project-osrm.org/table/v1/driving"
MAX_NODES_LIMIT = 150  # Giới hạn an toàn chống tràn RAM & timeout OSRM

# ============================================================================
# 🛡️ 1. VALIDATION & LÀM SẠCH ĐẦU VÀO CHỐNG CRASH
# ============================================================================
def _sanitize_geo_df(df: pd.DataFrame, id_col: str) -> pd.DataFrame:
    """Lọc tọa độ hợp lệ (trong lãnh thổ VN) và loại bỏ dòng lỗi/rỗng."""
    clean = df.copy()
    clean["LAT"] = pd.to_numeric(clean.get("LAT"), errors="coerce")
    clean["LNG"] = pd.to_numeric(clean.get("LNG"), errors="coerce")
    clean = clean.dropna(subset=["LAT", "LNG"])
    clean = clean[(clean["LAT"].between(8.0, 24.5)) & (clean["LNG"].between(102.0, 110.0))]
    clean[id_col] = clean[id_col].astype(str).str.strip()
    return clean[clean[id_col] != ""].drop_duplicates(subset=[id_col]).reset_index(drop=True)

def _match_node_traffic_factor(location_str: str, traffic_tuple: tuple, time_col: str) -> float:
    """Ánh xạ hệ số tắc đường K_i của điểm i từ dữ liệu cache bất biến."""
    if not traffic_tuple or not location_str:
        return 1.0
    loc_low = str(location_str).lower()
    vals = []
    for ward, factor_dict in traffic_tuple:
        val = max(1.0, float(dict(factor_dict).get(time_col, 1.0)))
        vals.append(val)
        if ward and ward in loc_low:
            return val
    return round(sum(vals) / len(vals), 2) if vals else 1.0

# ============================================================================
# ⚡ 2. OSRM & SIGNATURE ENGINE (CÓ @st.cache_data CHỐNG TRÀN RAM)
# ============================================================================
@st.cache_data(ttl=3600, max_entries=10, show_spinner=False)
def fetch_osrm_matrix_cached(coords_tuple: tuple[tuple[float, float], ...], chunk_size: int = 45) -> list[list[float]]:
    """
    Gọi OSRM Table API có cache RAM (tối đa 10 phiên, tự hủy sau 1h).
    Tự động chia lô (chunking) và bắt lỗi mạng an toàn.
    """
    n = len(coords_tuple)
    dist_km = [[0.0] * n for _ in range(n)]
    coords_str_list = [f"{lng:.6f},{lat:.6f}" for lat, lng in coords_tuple]

    session = requests.Session()
    for s_start in range(0, n, chunk_size):
        s_end = min(s_start + chunk_size, n)
        for d_start in range(0, n, chunk_size):
            d_end = min(d_start + chunk_size, n)

            local_idx = list(range(s_start, s_end)) + [i for i in range(d_start, d_end) if not (s_start <= i < s_end)]
            url = f"{OSRM_TABLE_URL}/{';'.join(coords_str_list[i] for i in local_idx)}"
            params = {
                "sources": ";".join(str(local_idx.index(i)) for i in range(s_start, s_end)),
                "destinations": ";".join(str(local_idx.index(i)) for i in range(d_start, d_end)),
                "annotations": "distance"
            }

            resp = session.get(url, params=params, timeout=20)
            resp.raise_for_status()
            data = resp.json()
            if data.get("code") != "Ok" or "distances" not in data:
                raise RuntimeError(f"OSRM lỗi: {data.get('message', 'Không xác định')}")

            sub_dists = data["distances"]
            for r_i, orig_s in enumerate(range(s_start, s_end)):
                for c_j, orig_d in enumerate(range(d_start, d_end)):
                    if orig_s != orig_d:
                        m = sub_dists[r_i][c_j]
                        dist_km[orig_s][orig_d] = round(m / 1000.0, 3) if (m is not None and m >= 0) else 9999.0
    return dist_km

@st.cache_data(ttl=1800, max_entries=10, show_spinner=False)
def solve_vrp_cached(
    wh_records: tuple,
    ord_records: tuple,
    veh_records: tuple,
    raw_dist_km: list,
    adj_dist_km: list,
    time_limit_sec: int
) -> dict:
    """
    Giải OR-Tools Multi-Depot Heterogeneous CVRP + Guided Local Search (có cache chống tràn RAM).
    """
    num_wh, num_ord, num_veh = len(wh_records), len(ord_records), len(veh_records)
    total_nodes = num_wh + num_ord

    starts = [v % num_wh for v in range(num_veh)]
    ends = [v % num_wh for v in range(num_veh)]

    manager = pywrapcp.RoutingIndexManager(total_nodes, num_veh, starts, ends)
    routing = pywrapcp.RoutingModel(manager)

    # 1. Chi phí cung đường (Fixed Cost + Variable Cost * D'_ij)
    for v_idx, veh in enumerate(veh_records):
        vc = max(1.0, float(veh["VARIABLE_COST"]))
        fc = max(0, int(round(float(veh["FIXED_COST"]))))

        def make_cost_cb(var_c):
            return lambda f_i, t_i: int(round(adj_dist_km[manager.IndexToNode(f_i)][manager.IndexToNode(t_i)] * var_c))

        cb_idx = routing.RegisterTransitCallback(make_cost_cb(vc))
        routing.SetArcCostEvaluatorOfVehicle(cb_idx, v_idx)
        routing.SetFixedCostOfVehicle(fc, v_idx)

    # 2. Ràng buộc Trọng tải (gram)
    demands_w = [0] * num_wh + [max(0, int(round(float(o["TOTAL_WEIGHT_KG"]) * 1000))) for o in ord_records]
    cap_w = [max(1, int(round(float(v["MAX_WEIGHT_KG"]) * 1000))) for v in veh_records]
    w_cb = routing.RegisterUnaryTransitCallback(lambda idx: demands_w[manager.IndexToNode(idx)])
    routing.AddDimensionWithVehicleCapacity(w_cb, 0, cap_w, True, "WeightCap")

    # 3. Ràng buộc Thể tích (x10000)
    demands_v = [0] * num_wh + [max(0, int(round(float(o["TOTAL_VOLUME_M3"]) * 10000))) for o in ord_records]
    cap_v = [max(1, int(round(float(v["MAX_VOLUME_M3"]) * 10000))) for v in veh_records]
    v_cb = routing.RegisterUnaryTransitCallback(lambda idx: demands_v[manager.IndexToNode(idx)])
    routing.AddDimensionWithVehicleCapacity(v_cb, 0, cap_v, True, "VolCap")

    # 4. Ràng buộc Quãng đường tối đa (mét - tính trên OSRM thực tế)
    dist_cb = routing.RegisterTransitCallback(
        lambda f_i, t_i: int(round(raw_dist_km[manager.IndexToNode(f_i)][manager.IndexToNode(t_i)] * 1000))
    )
    max_dists = [max(1000, int(round((float(v["MAX_DISTANCE"]) or 150.0) * 1000))) for v in veh_records]
    routing.AddDimensionWithVehicleCapacity(dist_cb, 0, max_dists, True, "DistLimit")

    # 5. Cho phép bỏ đơn (Penalty lớn) nếu quá tải toàn hạm đội
    for node_idx in range(num_wh, total_nodes):
        routing.AddDisjunction([manager.NodeToIndex(node_idx)], 10_000_000_000)

    # 6. Path Cheapest Arc + Guided Local Search
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    params.time_limit.FromSeconds(int(time_limit_sec))

    solution = routing.SolveWithParameters(params)
    if not solution:
        return {"ok": False, "routes": [], "stops": [], "unassigned": [o["ORDER_ID"] for o in ord_records]}

    routes_summary, stop_details, assigned_set = [], [], set()

    for v_idx in range(num_veh):
        index = routing.Start(v_idx)
        if routing.IsEnd(solution.Value(routing.NextVar(index))):
            continue

        veh = veh_records[v_idx]
        wh = wh_records[starts[v_idx]]
        route_nodes, tot_raw, tot_adj, tot_w, tot_v, step = [], 0.0, 0.0, 0.0, 0.0, 0

        while not routing.IsEnd(index):
            node = manager.IndexToNode(index)
            next_index = solution.Value(routing.NextVar(index))
            next_node = manager.IndexToNode(next_index)

            tot_raw += raw_dist_km[node][next_node]
            tot_adj += adj_dist_km[node][next_node]

            if node < num_wh:
                route_nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
            else:
                o_idx = node - num_wh
                assigned_set.add(o_idx)
                o = ord_records[o_idx]
                tot_w += float(o["TOTAL_WEIGHT_KG"])
                tot_v += float(o["TOTAL_VOLUME_M3"])
                route_nodes.append(f"📦 {o['ORDER_ID']}")
                step += 1
                stop_details.append({
                    "Mã Xe": veh["ID_VEHICLE"], "Loại Xe": veh["TRUCK"], "Kho Xuất Phát": wh["ID_WAREHOUSE"],
                    "Thứ Tự": step, "Mã Đơn": o["ORDER_ID"], "Khách Hàng": o["CUSTOMER_NAME"],
                    "Địa Chỉ": o["LOCATION"], "Tải Trọng (kg)": round(float(o["TOTAL_WEIGHT_KG"]), 2),
                    "Thể Tích (m³)": round(float(o["TOTAL_VOLUME_M3"]), 3)
                })
            index = next_index

        route_nodes.append(f"🏭 {wh['ID_WAREHOUSE']}")
        total_cost = float(veh["FIXED_COST"]) + tot_adj * float(veh["VARIABLE_COST"])

        routes_summary.append({
            "Mã Xe": veh["ID_VEHICLE"], "Loại Xe": veh["TRUCK"], "Kho Xuất Phát": wh["NAME"],
            "Số Điểm": step, "Lộ Trình": " ➔ ".join(route_nodes),
            "Quãng Đường OSRM (km)": round(tot_raw, 2),
            "Quãng Đường Quy Đổi Tắc Đường (km)": round(tot_adj, 2),
            "Tải Trọng (kg)": f"{tot_w:,.1f} / {float(veh['MAX_WEIGHT_KG']):,.0f}",
            "Thể Tích (m³)": f"{tot_v:,.2f} / {float(veh['MAX_VOLUME_M3']):,.1f}",
            "Chi Phí Dự Kiến (VNĐ)": round(total_cost, 0)
        })

    unassigned = [ord_records[i]["ORDER_ID"] for i in range(num_ord) if i not in assigned_set]
    return {"ok": True, "routes": routes_summary, "stops": stop_details, "unassigned": unassigned}

# ============================================================================
# 🖥️ 3. GIAO DIỆN MODULE 3: ROUTING & DISPATCH ENGINE
# ============================================================================
def render_routing_engine_tab():
    st.header("🚛 Module 3: OSRM + OR-Tools Routing Engine")
    st.caption("⚡ *Gom đơn Full Flexible ➔ Quét OSRM đường bộ × Hệ số K_ij = (K_i + K_j)/2 ➔ Tối ưu đa kho & đội xe bằng OR-Tools.*")

    # 1. Rào chắn kiểm tra dữ liệu đầu vào
    missing = [
        lbl for key, lbl in [("fleet_final_df", "Hạm đội xe"), ("wh_final_df", "Danh sách kho"), ("ord_final_df", "Danh sách đơn hàng")]
        if key not in st.session_state or st.session_state[key].empty
    ]
    if missing:
        st.error("⛔ Thiếu dữ liệu đầu vào từ Tab 1: **" + ", ".join(missing) + "**.")
        return

    df_wh = _sanitize_geo_df(st.session_state["wh_final_df"], "ID_WAREHOUSE")
    df_ord = _sanitize_geo_df(st.session_state["ord_final_df"], "ORDER_ID")
    df_veh = st.session_state["fleet_final_df"].copy()

    # Lọc xe hợp lệ (tải trọng & thể tích > 0)
    df_veh["MAX_WEIGHT_KG"] = df_veh["MAX_WEIGHT_KG"].apply(parse_num)
    df_veh["MAX_VOLUME_M3"] = df_veh["MAX_VOLUME_M3"].apply(parse_num)
    df_veh["FIXED_COST"]    = df_veh["FIXED_COST"].apply(parse_num)
    df_veh["VARIABLE_COST"] = df_veh["VARIABLE_COST"].apply(parse_num)
    df_veh["MAX_DISTANCE"]  = df_veh["MAX_DISTANCE"].apply(lambda x: parse_num(x) or 150.0)
    df_veh = df_veh[(df_veh["MAX_WEIGHT_KG"] > 0) & (df_veh["MAX_VOLUME_M3"] > 0)].reset_index(drop=True)

    if df_wh.empty or df_ord.empty or df_veh.empty:
        st.error("⛔ Dữ liệu Kho, Đơn hàng (có tọa độ VN) hoặc Xe hợp lệ đang trống. Vui lòng kiểm tra lại Tab 1!")
        return

    if len(df_wh) + len(df_ord) > MAX_NODES_LIMIT:
        st.error(f"⛔ Tổng số điểm ({len(df_wh) + len(df_ord)}) vượt quá giới hạn an toàn ({MAX_NODES_LIMIT} điểm) để tránh tràn RAM.")
        return

    # 2. Tham số chạy mô phỏng
    c1, c2, c3 = st.columns([2, 2, 1.5])
    day_opt = c1.selectbox("📅 Ngày mô phỏng tắc đường:", ["T2", "T3", "T4", "T5", "T6", "T7", "CN"], key="m3_day")
    ca_opt = c2.selectbox("🚦 Khung giao thông áp dụng:", ["CA1", "CA2", "CA3", "CA4"], key="m3_ca")
    time_limit = c3.number_input("⏱️ Thời gian giải OR-Tools (giây):", min_value=2, max_value=45, value=8, key="m3_tlim")
    time_col = f"{day_opt}_{ca_opt}"

    if st.button("🚀 Quét Ma Trận OSRM & Chạy Tối Ưu OR-Tools", type="primary", use_container_width=True):
        with st.spinner("Đang lấy khoảng cách thực tế OSRM, tính K_ij = (K_i + K_j)/2 và tối ưu OR-Tools..."):
            try:
                nodes_df = pd.concat([
                    df_wh[["ID_WAREHOUSE", "LOCATION", "LAT", "LNG"]].rename(columns={"ID_WAREHOUSE": "NODE_ID"}),
                    df_ord[["ORDER_ID", "LOCATION", "LAT", "LNG"]].rename(columns={"ORDER_ID": "NODE_ID"})
                ], ignore_index=True)

                # Chuyển sang tuple bất biến để hash cache cực nhẹ
                coords_tuple = tuple(zip(nodes_df["LAT"].round(6), nodes_df["LNG"].round(6)))
                raw_mat = fetch_osrm_matrix_cached(coords_tuple)

                traffic_raw = st.session_state.get("pre_routing_config", {}).get("traffic_matrix", [])
                traffic_tuple = tuple(
                    (str(r.get("WARD", "")).strip().lower(), tuple((k, float(v)) for k, v in r.items() if k not in ["WARD", "ZONE"]))
                    for r in traffic_raw
                )

                k_factors = [_match_node_traffic_factor(loc, traffic_tuple, time_col) for loc in nodes_df["LOCATION"]]
                nodes_df["TRAFFIC_K"] = k_factors

                n = len(nodes_df)
                adj_mat = [
                    [0.0 if i == j else round(raw_mat[i][j] * ((k_factors[i] + k_factors[j]) / 2.0), 3) for j in range(n)]
                    for i in range(n)
                ]

                # Đóng gói bản ghi dạng tuple gọn nhẹ đưa vào solver cache
                wh_tup = tuple(df_wh[["ID_WAREHOUSE", "NAME"]].to_dict("records"))
                ord_cols = ["ORDER_ID", "CUSTOMER_NAME", "LOCATION", "TOTAL_WEIGHT_KG", "TOTAL_VOLUME_M3"]
                df_ord_clean = df_ord[ord_cols].copy()
                df_ord_clean["TOTAL_WEIGHT_KG"] = df_ord_clean["TOTAL_WEIGHT_KG"].apply(parse_num)
                df_ord_clean["TOTAL_VOLUME_M3"] = df_ord_clean["TOTAL_VOLUME_M3"].apply(parse_num)
                ord_tup = tuple(df_ord_clean.to_dict("records"))
                veh_tup = tuple(df_veh[["ID_VEHICLE", "TRUCK", "MAX_WEIGHT_KG", "MAX_VOLUME_M3", "FIXED_COST", "VARIABLE_COST", "MAX_DISTANCE"]].to_dict("records"))

                res = solve_vrp_cached(wh_tup, ord_tup, veh_tup, raw_mat, adj_mat, int(time_limit))

                st.session_state["m3_view"] = {
                    "res": res, "nodes_df": nodes_df, "raw_mat": raw_mat, "adj_mat": adj_mat, "total_veh": len(df_veh)
                }
            except requests.exceptions.RequestException as net_err:
                st.error(f"🌐 Lỗi kết nối tới máy chủ OSRM (vui lòng thử lại sau vài giây): {net_err}")
                return
            except Exception as e:
                st.error(f"❌ Lỗi xử lý định tuyến: {e}")
                return

    # 3. Hiển thị kết quả
    if "m3_view" in st.session_state:
        view = st.session_state["m3_view"]
        res, nodes_df, raw_mat, adj_mat = view["res"], view["nodes_df"], view["raw_mat"], view["adj_mat"]

        st.divider()
        with st.expander("📐 Xem Ma Trận OSRM Gốc (D_ij) & Quy Đổi Tắc Đường D'_ij = D_ij × (K_i + K_j)/2", expanded=False):
            st.dataframe(nodes_df[["NODE_ID", "LOCATION", "TRAFFIC_K"]], use_container_width=True, hide_index=True)
            t1, t2 = st.tabs(["🚦 Ma trận quy đổi tắc đường D'_ij (km)", "🛣️ Ma trận OSRM gốc D_ij (km)"])
            with t1:
                st.dataframe(pd.DataFrame(adj_mat, index=nodes_df["NODE_ID"], columns=nodes_df["NODE_ID"]), use_container_width=True)
            with t2:
                st.dataframe(pd.DataFrame(raw_mat, index=nodes_df["NODE_ID"], columns=nodes_df["NODE_ID"]), use_container_width=True)

        if not res["ok"] or not res["routes"]:
            st.warning("⚠️ OR-Tools không tìm được phương án phù hợp. Hãy tăng thời gian giải hoặc kiểm tra tải trọng xe!")
            return

        routes_df = pd.DataFrame(res["routes"])
        stops_df = pd.DataFrame(res["stops"])

        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Số Xe Huy Động", f"{len(routes_df)} / {view['total_veh']} xe")
        k2.metric("Quãng Đường OSRM Gốc", f"{routes_df['Quãng Đường OSRM (km)'].sum():,.1f} km")
        k3.metric("Quãng Đường Quy Đổi K_ij", f"{routes_df['Quãng Đường Quy Đổi Tắc Đường (km)'].sum():,.1f} km")
        k4.metric("Tổng Chi Phí Dự Kiến", f"{routes_df['Chi Phí Dự Kiến (VNĐ)'].sum():,.0f} đ")

        if res["unassigned"]:
            st.warning(f"⚠️ Có **{len(res['unassigned'])} đơn** chưa xếp được do vượt sức chứa hạm đội: `{', '.join(res['unassigned'])}`")

        st.markdown("### 🚚 1. Bảng Điều Phối Tuyến Đường Tối Ưu")
        st.dataframe(routes_df, use_container_width=True, hide_index=True)

        st.markdown("### 📋 2. Chi Tiết Thứ Tự Điểm Giao Hàng")
        st.dataframe(stops_df, use_container_width=True, hide_index=True)

        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            routes_df.to_excel(writer, sheet_name="TONG_HOP_TUYEN", index=False)
            stops_df.to_excel(writer, sheet_name="CHI_TIET_DIEM_GIAO", index=False)
            pd.DataFrame(adj_mat, index=nodes_df["NODE_ID"], columns=nodes_df["NODE_ID"]).to_excel(writer, sheet_name="MA_TRAN_K_IJ")
            pd.DataFrame(raw_mat, index=nodes_df["NODE_ID"], columns=nodes_df["NODE_ID"]).to_excel(writer, sheet_name="MA_TRAN_OSRM_GOC")

        st.download_button(
            label="⬇️ Tải Kết Quả Định Tuyến (ROUTING_PLAN.xlsx)",
            data=buf.getvalue(),
            file_name="ROUTING_PLAN.xlsx",
            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
            type="primary"
        )
