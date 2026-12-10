"""
Веб-интерфейс к vehicle_routing.py.

Запуск:
    streamlit run app.py

1. Загрузить CSV → «Определить координаты» (ручные → кэш → Nominatim).
2. Спорные адреса: оставить примерную точку или вставить координаты из Яндекс Карт
   (сохраняются в manual_coords.csv и подхватываются в следующие разы).
3. Число курьеров и смена → «Построить маршруты» → карта и путевые листы.
"""

from __future__ import annotations

import datetime as dt
from dataclasses import replace
from pathlib import Path
from urllib.parse import quote

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

import vehicle_routing as vr
from github_store import GitHubStore

st.set_page_config(page_title="Маршруты доставки", page_icon="🚚", layout="wide")

BASE = vr.Config()


def to_seconds(t: dt.time) -> int:
    return t.hour * vr.HOUR + t.minute * 60


def to_time(seconds: int) -> dt.time:
    return dt.time(seconds // vr.HOUR, seconds % vr.HOUR // 60)


GRAPH_LABELS = {"moscow": "улицы", "moscow_service": "улицы и дворы"}


def available_graphs() -> dict[str, Path]:
    """Графы в graph/ (сжатые или нет), по одному на имя; основной — первым."""
    found: dict[str, Path] = {}
    for f in sorted(Path("graph").glob("*")):
        if not (f.name.endswith(".pkl.gz") or ".graphml" in f.name):
            continue
        stem = f.name.split(".")[0]
        found.setdefault(stem, Path("graph") / f"{stem}.graphml")
    if not found:
        found["moscow"] = BASE.graph_path
    ordered = sorted(found, key=lambda s: (s != BASE.graph_path.name.split(".")[0], s))
    return {f"{GRAPH_LABELS.get(s, s)} ({s})": found[s] for s in ordered}


@st.cache_resource(show_spinner="Загружаю граф дорог (один раз за сессию сервера)...")
def get_graph(path: str):
    return vr.load_road_graph(Path(path))


# Файлы, которые должны переживать перезапуск облака: путь в ветке → локальный путь
SYNCED = {"cache/geocode.csv": BASE.geocode_cache, "manual_coords.csv": BASE.manual_coords}


def github_error(exc: Exception) -> str:
    """Понятное объяснение ошибок GitHub API — чаще всего это права токена."""
    status = getattr(getattr(exc, "response", None), "status_code", None)
    if status == 401:
        return ("GitHub не принял токен (401): он неверный или истёк. Создайте новый и "
                "обновите Secrets приложения.")
    if status in (403, 404):
        return (f"GitHub отказал токену ({status}): нет прав на запись в репозиторий. "
                "Нужен fine-grained токен с доступом к этому репозиторию и правом "
                "Repository permissions → Contents: Read and write. "
                "Кэш адресов пока не будет сохраняться между перезапусками.")
    return str(exc)


MERGERS = {"cache/geocode.csv": vr.merge_geocode_caches,
           "manual_coords.csv": vr.merge_manual_files}


DEFAULT_REPO = "choodnovsky/geographija"
SECRETS_HELP = ('В Settings → Secrets приложения должно быть:\n\n'
                '```toml\n[github]\ntoken = "github_pat_..."\n```')


def read_github_secrets() -> tuple[tuple[str, str, str] | None, str | None]:
    """→ ((token, repo, branch) или None, описание проблемы или None).
    Понимает [github] token/repo/branch и плоский GITHUB_TOKEN; repo по умолчанию — этот."""
    try:
        secrets = st.secrets.to_dict()
    except Exception:  # файла секретов нет — обычный локальный запуск
        return None, None
    section = secrets.get("github")
    section = section if isinstance(section, dict) else {}
    token = section.get("token") or secrets.get("GITHUB_TOKEN") or secrets.get("github_token")
    if not token:
        if secrets:
            return None, "В секретах не найден токен GitHub, кэш адресов не сохраняется. " + SECRETS_HELP
        return None, None
    repo = section.get("repo") or secrets.get("GITHUB_REPO") or DEFAULT_REPO
    return (str(token).strip(), str(repo).strip(), section.get("branch") or "data"), None


@st.cache_resource(show_spinner="Загружаю кэш адресов из GitHub...")
def get_store() -> GitHubStore | None:
    """Хранилище в ветке GitHub — только если в секретах есть [github]. Локально — None,
    файлы просто лежат на диске. Файлы из ветки сливаются с локальными, а не
    перезаписывают их, и объединённая версия сразу отправляется обратно."""
    conf, _ = read_github_secrets()
    if conf is None:
        return None
    store = GitHubStore(*conf)
    store.error = None
    try:
        store.ensure_branch()
        for remote, local in SYNCED.items():
            tmp = local.with_name(local.name + ".remote")
            if store.download(remote, tmp):
                MERGERS[remote](local, tmp)
                tmp.unlink()
            store.upload(remote, local, "Кэш адресов: слияние при старте")
    except Exception as exc:
        store.error = github_error(exc)
    return store


def sync(message: str) -> None:
    """Коммитит изменившиеся кэш и ручные координаты в ветку GitHub."""
    if store is None:
        return
    try:
        for remote, local in SYNCED.items():
            store.upload(remote, local, message)
        store.error = None
    except Exception as exc:
        already_shown = store.error is not None  # красная плашка вверху уже есть
        store.error = github_error(exc)
        if not already_shown:
            st.error(f"Не удалось сохранить в GitHub — после перезапуска это пропадёт. "
                     f"{store.error}")


def storage_status() -> None:
    problem = read_github_secrets()[1]
    if problem:
        st.error(problem)
    elif store is None:
        st.caption("Кэш адресов и ручные координаты хранятся на диске этого компьютера.")
    elif store.error:
        st.error("Кэш адресов НЕ сохраняется: после перезапуска приложения вписанные "
                 f"координаты пропадут. {store.error}")
    else:
        st.caption(f"Кэш адресов и ручные координаты сохраняются в GitHub "
                   f"(ветка `{store.branch}`).")


store = get_store()
state = st.session_state
st.title("Маршруты доставки")
st.caption(f"Склад: {BASE.depot_name} ({BASE.depot_lat:.5f}, {BASE.depot_lon:.5f})")
storage_status()

# ================================================================
# 1. ЗАГРУЗКА И КООРДИНАТЫ
# ================================================================

st.header("1. Адреса")
uploaded = st.file_uploader(
    "CSV с колонкой address (можно с lat, lon; разделитель «,» или «;»)", type=["csv"]
)
if uploaded is None:
    st.stop()

if state.get("file_id") != uploaded.file_id:  # новый файл — начинаем заново
    for key in ("df", "n_input", "result"):
        state.pop(key, None)
    state.file_id = uploaded.file_id

if st.button("Определить координаты", type="primary"):
    try:
        raw = vr.read_deliveries(uploaded)
    except vr.InputDataError as exc:
        st.error(str(exc))
        st.stop()
    bar = st.progress(0.0, text="Ищу координаты...")
    df = vr.geocode_missing(
        raw, BASE, keep_unlocated=True,
        progress=lambda n, total, a: bar.progress(n / total, text=f"Nominatim {n}/{total}: {a}"),
    )
    bar.empty()
    state.df, state.n_input, state.result = df, len(raw), None
    sync("Кэш геокодинга: новые адреса")

if "df" not in state:
    st.stop()

df: pd.DataFrame = state.df
not_found = df["lat"].isna() | df["lon"].isna()
approx = df["approx"] & ~not_found
c1, c2, c3 = st.columns(3)
c1.metric("Точно", int((~not_found & ~approx).sum()))
c2.metric("Примерно (дом не найден)", int(approx.sum()))
c3.metric("Не найдено", int(not_found.sum()))

if (approx | not_found).any():
    st.subheader("Спорные адреса")
    st.write(
        "Откройте адрес в Яндекс Картах, кликните по дому и вставьте координаты "
        "(например, `55.762215, 37.613020`) в колонку «Координаты». Если примерная точка "
        "устраивает — отметьте «Оставить», и адрес больше не будет спорным. "
        "Ненайденные без координат в маршрут не попадут. Всё запоминается для следующих запусков."
    )
    disputed = df.loc[approx | not_found, ["address"]].copy()
    disputed["Статус"] = ["не найден" if nf else "примерно" for nf in not_found[disputed.index]]
    disputed["Координаты"] = ""
    disputed["Оставить"] = False
    disputed["Яндекс"] = [f"https://yandex.ru/maps/?text={quote(a)}" for a in disputed["address"]]
    disputed = disputed[["address", "Статус", "Координаты", "Оставить", "Яндекс"]]
    edited = st.data_editor(
        disputed,
        hide_index=True,
        disabled=["address", "Статус", "Яндекс"],
        column_config={
            "address": st.column_config.TextColumn("Адрес", width="large"),
            "Координаты": st.column_config.TextColumn(
                "Координаты", help="Широта, долгота — как показывает Яндекс"
            ),
            "Оставить": st.column_config.CheckboxColumn(
                "Оставить", help="Запомнить примерную точку как правильную"
            ),
            "Яндекс": st.column_config.LinkColumn("Яндекс", display_text="открыть"),
        },
        key=f"disputed_{state.file_id}",
    )

    b1, b2 = st.columns(2)
    save_clicked = b1.button("Сохранить", type="primary")
    keep_all = b2.button(f"Оставить все примерные ({int(approx.sum())})",
                         disabled=not approx.any(),
                         help="Запомнить все примерные точки как правильные; "
                              "вписанные координаты тоже сохранятся")
    if save_clicked or keep_all:
        saved, errors = {}, []
        for idx, row in edited.iterrows():
            text = str(row["Координаты"]).strip()
            if not text:
                if (keep_all or row["Оставить"]) and approx[idx]:
                    saved[row["address"]] = (float(df.at[idx, "lat"]), float(df.at[idx, "lon"]))
                    df.loc[idx, "approx"] = False
                continue
            coords = vr.parse_coords(text)
            if coords is None:
                errors.append(f"{row['address']}: «{text}»")
                continue
            df.loc[idx, ["lat", "lon", "approx"]] = [coords[0], coords[1], False]
            saved[row["address"]] = coords
        if saved:
            vr.set_manual_coords(BASE.manual_coords, saved)
            state.df, state.result = df, None
            sync(f"Подтверждённые координаты: {len(saved)} адр.")
        if errors:
            st.error("Не разобраны (нужно «55.762215, 37.613020» в пределах Москвы):\n\n"
                     + "\n\n".join(errors))
        else:
            st.rerun()

# ================================================================
# 2. ПАРАМЕТРЫ
# ================================================================

st.header("2. Курьеры и смена")
with st.form("params"):
    c1, c2, c3 = st.columns(3)
    auto = c1.checkbox("Число курьеров — автоматически", value=True)
    n_couriers = c1.number_input("Курьеров", min_value=1, max_value=50, value=6,
                                 help="Используется, если снята галочка «автоматически»")
    start = c2.time_input("Начало смены", value=to_time(BASE.work_start), step=900)
    end = c2.time_input("Конец смены", value=to_time(BASE.work_end), step=900)
    speed = c3.number_input("Средняя скорость, км/ч", 5.0, 60.0, BASE.avg_speed_kmh, 1.0)
    stop_min = c3.number_input("Минут на заказ", 1, 120, BASE.stop_time // 60)
    with st.expander("Дополнительно"):
        graphs = available_graphs()
        graph_name = st.selectbox(
            "Граф дорог", list(graphs), index=0,
            help="«улицы и дворы» (drive_service) — маршрут заезжает во дворы",
        )
        time_limit = st.slider("Секунд OR-Tools на зону", 3, 60, BASE.solver_time_limit_s,
                               help="Больше — маршрут чуть лучше, ждать дольше")
        to_pages = st.checkbox("Сохранить карту для GitHub Pages (docs/index.html)",
                               value=store is None,  # в облаке файл всё равно не попадёт в git
                               help="Имеет смысл при локальном запуске: потом git push")
    submitted = st.form_submit_button("Построить маршруты", type="primary")

if submitted:
    try:
        cfg = replace(
            BASE,
            n_couriers=None if auto else int(n_couriers),
            work_start=to_seconds(start),
            work_end=to_seconds(end),
            avg_speed_kmh=float(speed),
            stop_time=int(stop_min) * 60,
            solver_time_limit_s=int(time_limit),
            pages_dir=BASE.pages_dir if to_pages else None,
            graph_path=graphs[graph_name],
        )
    except ValueError as exc:
        st.error(str(exc))
        st.stop()

    located = df.dropna(subset=["lat", "lon"]).reset_index(drop=True)
    if located.empty:
        st.error("Нет ни одного адреса с координатами")
        st.stop()
    if len(located) < len(df):
        st.warning(f"Без координат и не попадут в маршрут: {len(df) - len(located)}")

    try:
        G = get_graph(str(cfg.graph_path))
    except vr.InputDataError as exc:
        st.error(str(exc))
        st.stop()

    with st.spinner("Матрица расстояний и зоны курьеров..."):
        problem = vr.build_problem(G, located, cfg)
        n = cfg.n_couriers or vr.estimate_couriers(problem, cfg)
        labels = vr.assign_zones(problem, n, cfg)
    bar = st.progress(0.0, text="Оптимизирую маршруты...")
    routes = vr.plan_routes(
        problem, labels, cfg,
        progress=lambda k, total: bar.progress(k / total, text=f"Маршрут {k}/{total} готов"),
    )
    bar.empty()

    report = vr.render_report(problem, routes, cfg, n_input=state.n_input)
    route_map = vr.build_map(G, problem, routes, cfg)
    html = route_map.get_root().render()

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    (cfg.output_dir / "report.txt").write_text(report, encoding="utf-8")
    (cfg.output_dir / "moscow_delivery.html").write_text(html, encoding="utf-8")
    if cfg.pages_dir is not None:
        cfg.pages_dir.mkdir(parents=True, exist_ok=True)
        (cfg.pages_dir / "index.html").write_text(html, encoding="utf-8")
        (cfg.pages_dir / ".nojekyll").touch()
    state.result = {"report": report, "html": html}

# ================================================================
# 3. РЕЗУЛЬТАТ
# ================================================================

if state.get("result"):
    st.header("3. Маршруты")
    components.html(state.result["html"], height=650)
    c1, c2 = st.columns(2)
    c1.download_button("Скачать карту (HTML)", state.result["html"],
                       file_name="moscow_delivery.html", mime="text/html")
    c2.download_button("Скачать путевые листы (TXT)", state.result["report"],
                       file_name="report.txt", mime="text/plain")
    st.code(state.result["report"], language=None)
