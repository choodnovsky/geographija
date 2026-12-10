"""
Развозка по Москве — Vehicle Routing Problem
============================================
Вход : deliveries_input.csv (колонка 'address', опционально 'lat', 'lon')
Выход: result/report.txt         — сводка и путевые листы
       result/moscow_delivery.html — интерактивная карта маршрутов
       docs/index.html             — та же карта для GitHub Pages

Запуск:
    python vehicle_routing.py
    python vehicle_routing.py -i orders.csv -n 6 --start 09:00 --end 18:00

Индексация во всех матрицах: 0 — склад, i ≥ 1 — остановка stops.iloc[i - 1].
"""

from __future__ import annotations

import argparse
import gzip
import io
import logging
import math
import pickle
import re
import sys
from dataclasses import dataclass, fields, replace
from datetime import datetime
from html import escape
from pathlib import Path
from urllib.parse import quote

import folium
from branca.element import MacroElement
from jinja2 import Template
import networkx as nx
import numpy as np
import osmnx as ox
import pandas as pd
from ortools.constraint_solver import pywrapcp, routing_enums_pb2
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from sklearn.cluster import KMeans

log = logging.getLogger("vrp")
HOUR = 3600


# ================================================================
# 1. ПАРАМЕТРЫ
# ================================================================


@dataclass(frozen=True)
class Config:
    # пути
    input_csv: Path = Path("deliveries_input.csv")
    graph_path: Path = Path("graph/moscow_service.graphml")
    output_dir: Path = Path("result")
    geocode_cache: Path = Path("cache/geocode.csv")
    manual_coords: Path = Path("manual_coords.csv")  # ручные координаты спорных адресов
    pages_dir: Path | None = Path("docs")  # копия карты для GitHub Pages; None — не писать

    # склад
    depot_lat: float = 55.759660
    depot_lon: float = 37.531388
    depot_name: str = "Склад Ермакова Роща"

    # смена и скорость (секунды от полуночи)
    work_start: int = 8 * HOUR
    work_end: int = 19 * HOUR
    avg_speed_kmh: float = 17.0  # средняя скорость с учётом пробок
    stop_time: int = 15 * 60  # время на один заказ

    # планирование
    n_couriers: int | None = None  # None — рассчитать автоматически
    shift_reserve: float = 0.85  # доля смены при оценке числа курьеров (запас на возврат)
    rebalance_target: float = 0.92  # зона «с запасом», если загрузка ниже этой доли смены
    rebalance_max_moves: int = 2000
    solver_time_limit_s: int = 15
    random_state: int = 42

    # геокодинг
    city: str = "Москва"
    nominatim_user_agent: str = "geographija-vrp/0.2"
    geocode_delay_s: float = 1.1  # политика Nominatim: не чаще 1 запроса в секунду

    # запасной расчёт расстояния, если пути по графу нет
    detour_factor: float = 1.35

    def __post_init__(self) -> None:
        if self.work_end <= self.work_start:
            raise ValueError("конец смены должен быть позже начала")
        if self.avg_speed_kmh <= 0:
            raise ValueError("скорость должна быть положительной")
        if self.n_couriers is not None and self.n_couriers < 1:
            raise ValueError("число курьеров должно быть ≥ 1")

    @property
    def max_shift(self) -> int:
        return self.work_end - self.work_start

    @property
    def speed_ms(self) -> float:
        return self.avg_speed_kmh * 1000 / HOUR


class InputDataError(Exception):
    """Ошибка во входных данных, понятная пользователю."""


def hhmm(seconds: float) -> str:
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}"


# ================================================================
# 2. ЧТЕНИЕ CSV И ГЕОКОДИНГ (с кэшем на диске)
# ================================================================


def read_deliveries(source) -> pd.DataFrame:
    """CSV с колонкой address (опц. lat, lon). source — путь или файловый объект
    (например, загруженный в Streamlit). Разделитель «,» или «;» (русский Excel)."""
    if isinstance(source, (str, Path)):
        path = Path(source)
        if not path.exists():
            raise InputDataError(
                f"Файл {path} не найден. Нужен CSV с колонкой 'address', например:\n"
                "address\nМосква ул. Тверская 1"
            )
        raw = path.read_bytes()
    else:
        raw = source.read()
    text = raw.decode("utf-8-sig") if isinstance(raw, bytes) else raw  # BOM от Excel
    sep = ";" if ";" in text.splitlines()[0] else ","
    df = pd.read_csv(io.StringIO(text), sep=sep)
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "address" not in df.columns:
        raise InputDataError(f"В файле нет колонки 'address' (есть: {list(df.columns)})")

    df = df.dropna(subset=["address"]).copy()
    df["address"] = df["address"].astype(str).str.strip()
    df = df[df["address"] != ""]
    for col in ("lat", "lon"):
        df[col] = pd.to_numeric(df[col], errors="coerce") if col in df.columns else float("nan")
    return df.reset_index(drop=True)


# Сокращения → полные слова, как в OSM. Nominatim плохо понимает «ул.», «пр-т» и т. п.
STREET_ABBR = {
    "ул": "улица", "пр-т": "проспект", "просп": "проспект", "пр-кт": "проспект",
    "б-р": "бульвар", "бул": "бульвар", "пер": "переулок", "ш": "шоссе",
    "пл": "площадь", "наб": "набережная", "пр-д": "проезд", "туп": "тупик",
}
# Москва (включая Новую Москву) — чтобы не находить одноимённые улицы в области
MOSCOW_VIEWBOX = ((55.14, 36.80), (56.03, 37.97))
HOUSE_RE = re.compile(
    r"\s(?:д\.?\s*)?(\d+[а-яё]?(?:\s*/\s*\d+)?(?:\s*(?:к|корп\.?|с|стр\.?)\s*\d+)?)$", re.I
)


def parse_address(address: str, city: str) -> tuple[str, str] | None:
    """«Москва 105037 ул. Первомайская 14» → («Первомайская улица», «14»).
    None, если номер дома не выделить."""
    text = re.sub(r"﻿|,", " ", address)
    text = re.sub(rf"\b(г\.?\s*)?{re.escape(city)}\b", " ", text, flags=re.I)
    text = re.sub(r"\b\d{6}\b", " ", text)  # почтовый индекс
    text = " " + re.sub(r"\s+", " ", text).strip()
    m = HOUSE_RE.search(text)
    if not m:
        return None
    words = []
    for w in text[: m.start()].split():
        key = w.lower().rstrip(".")
        words.append(STREET_ABBR.get(key, w))
    street = " ".join(words)
    return (street, norm_house(m.group(1))) if street else None


def norm_house(house: str) -> str:
    """«20 стр. 3» → «20с3», «8 корп 1» → «8к1» — как в OSM."""
    h = house.lower().replace(" ", "")
    return re.sub(r"корпус|корп\.?", "к", re.sub(r"строение|стр\.?", "с", h))


def load_geocode_cache(path: Path) -> dict[str, tuple[float, float, bool]]:
    if not path.exists():
        return {}
    cached = pd.read_csv(path, encoding="utf-8")
    if "exact" not in cached.columns:
        # Кэш от старой версии: свободный запрос без проверки дома — пере-геокодируем
        log.warning("Кэш %s старого формата (без проверки номера дома) — адреса будут "
                    "геокодированы заново, файл перезапишется", path)
        return {}
    return {
        a: (float(lat), float(lon), bool(e))
        for a, lat, lon, e in zip(cached["address"], cached["lat"], cached["lon"],
                                  cached["exact"], strict=True)
    }


def save_geocode_cache(path: Path, cache: dict[str, tuple[float, float, bool]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    rows = [(a, *v) for a, v in sorted(cache.items())]
    pd.DataFrame(rows, columns=["address", "lat", "lon", "exact"]).to_csv(path, index=False)


def same_house(requested: str, found: str) -> bool:
    """«7» ≈ «7/5с1», «55» ≈ «55к2»: совпадает основной номер (и литера, если запрошена).
    В OSM у дома часто дробь, корпус или строение, которых нет в заявке."""
    req, got = norm_house(requested), norm_house(found)
    if not got:
        return False
    if req == got:
        return True
    req_main = re.match(r"\d+[а-яё]?", req)
    got_main = re.match(r"\d+[а-яё]?", got)
    if not req_main or not got_main:
        return False
    if req_main.group() == got_main.group():
        return True
    # запрошено «31» без литеры, найдено «31г» — тот же дом
    return req_main.group().isdigit() and re.match(r"\d+", got).group() == req_main.group()


def geocode_one(address: str, geocode, cfg: Config) -> tuple[float, float, bool, str] | None:
    """Сначала структурированный запрос (улица и дом отдельно), затем свободный.
    Берётся первый кандидат с совпавшим номером дома. exact=False — дом не
    подтверждён, точка где-то на улице."""
    opts = dict(country_codes="ru", viewbox=MOSCOW_VIEWBOX, bounded=True,
                addressdetails=True, exactly_one=False, limit=5)
    parsed = parse_address(address, cfg.city)
    if parsed:
        street, house = parsed
        queries = [{"street": f"{house} {street}", "city": cfg.city},
                   f"{street} {house}, {cfg.city}"]
    else:
        house = None
        queries = [address if cfg.city.lower() in address.lower() else f"{cfg.city}, {address}"]

    first = None
    for query in queries:
        candidates = geocode(query, **opts) or []
        first = first or (candidates[0] if candidates else None)
        if house is None:
            break
        for loc in candidates:
            if same_house(house, loc.raw.get("address", {}).get("house_number", "")):
                return loc.latitude, loc.longitude, True, ""
    if first is None:
        return None
    found = first.raw.get("address", {})
    desc = f"{found.get('road', '?')}, дом {found.get('house_number', 'не указан')}"
    return first.latitude, first.longitude, False, desc


# ---- ручные координаты ----
# Спорные адреса скрипт сам дописывает в manual_coords.csv со ссылкой на Яндекс Карты.
# Остаётся открыть ссылку, скопировать координаты точки («55.757123, 37.615456»)
# в колонку coords — при следующих запусках адрес берётся отсюда.
MANUAL_COLUMNS = ["address", "coords", "yandex"]
COORDS_RE = re.compile(r"(-?\d+\.\d+)\s*[,;\s]\s*(-?\d+\.\d+)")


def parse_coords(text: str) -> tuple[float, float] | None:
    """«55.757123, 37.615456» → (lat, lon). Перепутанный порядок исправляется."""
    m = COORDS_RE.search(str(text))
    if not m:
        return None
    a, b = float(m.group(1)), float(m.group(2))
    (lat_min, lon_min), (lat_max, lon_max) = MOSCOW_VIEWBOX
    for lat, lon in ((a, b), (b, a)):
        if lat_min <= lat <= lat_max and lon_min <= lon <= lon_max:
            return lat, lon
    return None


def read_manual(path: Path) -> pd.DataFrame:
    if not path.exists():
        return pd.DataFrame(columns=MANUAL_COLUMNS)
    df = pd.read_csv(path, sep=None, engine="python", encoding="utf-8-sig", dtype=str)
    df.columns = [str(c).strip().lower() for c in df.columns]
    for col in MANUAL_COLUMNS:
        if col not in df.columns:
            df[col] = ""
    return df[MANUAL_COLUMNS].fillna("")


def load_manual_coords(path: Path) -> dict[str, tuple[float, float]]:
    coords = {}
    for row in read_manual(path).itertuples(index=False):
        if not row.coords.strip():
            continue
        parsed = parse_coords(row.coords)
        if parsed is None:
            log.warning("%s: не разобраны координаты %r для «%s» — нужен формат "
                        "«55.757123, 37.615456» в пределах Москвы", path, row.coords, row.address)
            continue
        coords[row.address.strip()] = parsed
    return coords


def add_to_manual(path: Path, addresses: list[str]) -> int:
    """Дописывает адреса с пустыми координатами и ссылкой на Яндекс. Уже внесённые не дублирует."""
    current = read_manual(path)
    known = set(current["address"].str.strip())
    new = [a for a in dict.fromkeys(addresses) if a not in known]
    if not new:
        return 0
    rows = pd.DataFrame({
        "address": new,
        "coords": "",
        "yandex": [f"https://yandex.ru/maps/?text={quote(a)}" for a in new],
    })
    # «;» и utf-8-sig — чтобы файл нормально открывался в русском Excel
    pd.concat([current, rows], ignore_index=True).to_csv(
        path, sep=";", index=False, encoding="utf-8-sig"
    )
    return len(new)


def set_manual_coords(path: Path, coords: dict[str, tuple[float, float]]) -> None:
    """Записывает координаты адресов в manual_coords.csv (обновляет или добавляет строки)."""
    current = read_manual(path)
    for address, (lat, lon) in coords.items():
        value = f"{lat:.6f}, {lon:.6f}"
        hit = current["address"].str.strip() == address
        if hit.any():
            current.loc[hit, "coords"] = value
        else:
            current.loc[len(current)] = [address, value,
                                         f"https://yandex.ru/maps/?text={quote(address)}"]
    current.to_csv(path, sep=";", index=False, encoding="utf-8-sig")


def merge_manual_files(target: Path, other: Path) -> None:
    """Сливает два manual_coords.csv в target. Вписанные координаты не теряются:
    при конфликте выигрывает target, пустое значение не затирает заполненное."""
    rows: dict[str, dict] = {}
    for src in (other, target):  # target последним — его значения приоритетнее
        for row in read_manual(src).to_dict("records"):
            key = row["address"].strip()
            if not key:
                continue
            if key in rows and not str(row["coords"]).strip():
                continue
            rows[key] = row
    if rows:
        pd.DataFrame(list(rows.values()), columns=MANUAL_COLUMNS).to_csv(
            target, sep=";", index=False, encoding="utf-8-sig")


def merge_geocode_caches(target: Path, other: Path) -> None:
    """Сливает два кэша геокодинга в target; точная координата важнее приблизительной."""
    merged = load_geocode_cache(other)
    for address, value in load_geocode_cache(target).items():
        if address not in merged or value[2] or not merged[address][2]:
            merged[address] = value
    if merged:
        save_geocode_cache(target, merged)


def geocode_missing(
    df: pd.DataFrame, cfg: Config, progress=None, keep_unlocated: bool = False
) -> pd.DataFrame:
    """Заполняет пустые lat/lon: ручные координаты → кэш → Nominatim.
    Колонка approx — адрес найден неточно (дом не подтверждён).
    progress(n, total, address) — для индикатора; keep_unlocated — не выбрасывать
    ненайденные адреса (нужно интерфейсу, чтобы предложить ввести координаты)."""
    df = df.copy()
    df["approx"] = False
    missing = df["lat"].isna() | df["lon"].isna()

    manual = load_manual_coords(cfg.manual_coords) if missing.any() else {}
    from_manual = missing & df["address"].isin(manual.keys())
    if from_manual.any():
        df.loc[from_manual, "lat"] = df.loc[from_manual, "address"].map(lambda a: manual[a][0])
        df.loc[from_manual, "lon"] = df.loc[from_manual, "address"].map(lambda a: manual[a][1])
        log.info("Координаты из %s: %d", cfg.manual_coords, int(from_manual.sum()))
        missing &= ~from_manual

    if missing.any():
        cache = load_geocode_cache(cfg.geocode_cache)
        todo = sorted(set(df.loc[missing, "address"]) - cache.keys())
        log.info("Без координат: %d, из них в кэше: %d, к запросу: %d",
                 int(missing.sum()), int(missing.sum()) - len(todo), len(todo))

        if todo:
            from geopy.extra.rate_limiter import RateLimiter
            from geopy.geocoders import Nominatim

            log.info("Геокодинг займёт ~%.0f мин", len(todo) * cfg.geocode_delay_s / 60)
            geocode = RateLimiter(
                Nominatim(user_agent=cfg.nominatim_user_agent, timeout=10).geocode,
                min_delay_seconds=cfg.geocode_delay_s, max_retries=2, swallow_exceptions=False,
            )
            try:
                for n, address in enumerate(todo, 1):
                    if progress:
                        progress(n, len(todo), address)
                    try:
                        found = geocode_one(address, geocode, cfg)
                    except Exception as exc:  # сетевые ошибки не должны ронять весь прогон
                        log.warning("[%d/%d] ошибка геокодинга %r: %s", n, len(todo), address, exc)
                        continue
                    if found is None:
                        log.warning("[%d/%d] адрес не найден: %s", n, len(todo), address)
                        continue
                    lat, lon, exact, desc = found
                    cache[address] = (round(lat, 6), round(lon, 6), exact)
                    if not exact:
                        log.warning("[%d/%d] дом не найден, точка приблизительная: %s "
                                    "(Nominatim нашёл: %s)", n, len(todo), address, desc)
            finally:
                save_geocode_cache(cfg.geocode_cache, cache)  # прогресс не теряется при Ctrl+C

        addresses = df.loc[missing, "address"]
        df.loc[missing, "lat"] = addresses.map({a: c[0] for a, c in cache.items()})
        df.loc[missing, "lon"] = addresses.map({a: c[1] for a, c in cache.items()})
        df.loc[missing, "approx"] = addresses.map(
            {a: not c[2] for a, c in cache.items()}
        ).fillna(False).astype(bool)

    bad = df["lat"].isna() | df["lon"].isna()
    if bad.any() and not keep_unlocated:
        log.warning("Отброшено %d адресов без координат: %s",
                    int(bad.sum()), "; ".join(df.loc[bad, "address"]))
    disputed = df.loc[bad | df["approx"], "address"].tolist()
    if disputed:
        added = add_to_manual(cfg.manual_coords, disputed)
        log.warning("Спорных адресов: %d (новых в %s: %d). Откройте ссылку на Яндекс Карты, "
                    "скопируйте координаты в колонку coords и запустите скрипт снова",
                    len(disputed), cfg.manual_coords, added)
    return (df if keep_unlocated else df[~bad]).reset_index(drop=True)


# ================================================================
# 3. ГРАФ ДОРОГ
# ================================================================


def compact_path(path: Path) -> Path:
    """graph/moscow.graphml → graph/moscow.pkl.gz"""
    return Path(path).with_name(Path(path).name.split(".graphml")[0].split(".pkl")[0] + ".pkl.gz")


def compact_graph(G: nx.MultiDiGraph) -> nx.MultiDiGraph:
    """Только то, что нужно маршрутам: координаты узлов и длины рёбер.
    Геометрия, названия и теги osmnx занимают ~90% памяти: граф с дворами
    вместо 4,6 ГБ занимает ~0,5 ГБ и грузится за секунду."""
    H = nx.MultiDiGraph(crs=G.graph.get("crs", "epsg:4326"))
    H.add_nodes_from((n, {"x": float(d["x"]), "y": float(d["y"])}) for n, d in G.nodes(data=True))
    H.add_edges_from((u, v, {"length": float(length)})
                     for u, v, length in G.edges(data="length", default=np.inf))
    return H


def load_road_graph(path: Path) -> nx.MultiDiGraph:
    """Граф дорог: наибольшая сильно связная компонента, только нужные поля.

    Ищет по порядку: компактный moscow.pkl.gz (см. --compact), moscow.graphml,
    moscow.graphml.gz."""
    path = Path(path)
    compact = compact_path(path)
    if compact.exists():
        with gzip.open(compact, "rb") as f:
            G = pickle.load(f)  # свой файл из репозитория
        log.info("Граф %s: %d узлов, %d рёбер", compact, len(G), G.number_of_edges())
        return G

    raw = path.with_name(compact.name.replace(".pkl.gz", ".graphml"))
    gz = raw.with_name(raw.name + ".gz")
    if raw.exists():
        G = ox.load_graphml(raw)
    elif gz.exists():
        with gzip.open(gz, "rt", encoding="utf-8") as f:
            G = ox.load_graphml(graphml_str=f.read())
    else:
        raise InputDataError(
            f"Граф {path} не найден. Скачайте его один раз:\n"
            "  python -c \"import osmnx as ox; ox.save_graphml(ox.graph_from_place("
            f"'Moscow, Russia', network_type='drive'), '{raw}')\"\n"
            f"и сожмите: python vehicle_routing.py -g {raw} --compact"
        )
    n_before = len(G)
    G = compact_graph(ox.truncate.largest_component(G, strongly=True))
    log.info("Граф: %d узлов, %d рёбер (отброшено несвязных узлов: %d)",
             len(G), G.number_of_edges(), n_before - len(G))
    return G


def save_compact_graph(path: Path) -> Path:
    """Конвертирует graphml в компактный .pkl.gz рядом с ним."""
    G = load_road_graph(Path(path).with_name(Path(path).name.split(".pkl")[0]))
    out = compact_path(path)
    with gzip.open(out, "wb", compresslevel=6) as f:
        pickle.dump(G, f, protocol=pickle.HIGHEST_PROTOCOL)
    log.info("Компактный граф → %s (%.1f МБ)", out, out.stat().st_size / 1e6)
    return out


def node_latlon(G: nx.MultiDiGraph, node: int) -> tuple[float, float]:
    return float(G.nodes[node]["y"]), float(G.nodes[node]["x"])


def haversine_m(a: tuple[float, float], b: tuple[float, float]) -> float:
    lat1, lon1, lat2, lon2 = map(math.radians, (*a, *b))
    h = (math.sin((lat2 - lat1) / 2) ** 2
         + math.cos(lat1) * math.cos(lat2) * math.sin((lon2 - lon1) / 2) ** 2)
    return 2 * 6_371_000 * math.asin(math.sqrt(h))


def distance_matrix(G: nx.MultiDiGraph, nodes: list[int], detour_factor: float) -> np.ndarray:
    """Кратчайшие расстояния (м) по графу. Дейкстра из scipy — секунды вместо минут."""
    index = {node: k for k, node in enumerate(G.nodes)}
    best: dict[tuple[int, int], float] = {}  # между двумя узлами может быть несколько рёбер
    for u, v, length in G.edges(data="length", default=np.inf):
        key = (index[u], index[v])
        best[key] = min(best.get(key, np.inf), float(length))
    rows, cols = zip(*best.keys(), strict=True)
    weights = np.maximum(np.fromiter(best.values(), float), 1e-6)  # нулевые рёбра → ε
    csr = csr_matrix((weights, (rows, cols)), shape=(len(index), len(index)))

    idx = np.array([index[n] for n in nodes])
    out = np.empty((len(nodes), len(nodes)))
    for start in range(0, len(nodes), 32):  # кусками, чтобы не держать N×V в памяти
        out[start:start + 32] = dijkstra(csr, indices=idx[start:start + 32])[:, idx]

    unreachable = np.argwhere(~np.isfinite(out))
    if len(unreachable):
        log.warning("Нет пути по графу для %d пар — беру прямое расстояние × %.2f",
                    len(unreachable), detour_factor)
        for i, j in unreachable:
            straight = haversine_m(node_latlon(G, nodes[i]), node_latlon(G, nodes[j]))
            out[i, j] = straight * detour_factor
    return np.rint(out).astype(np.int64)


def path_latlon(G: nx.MultiDiGraph, u: int, v: int) -> list[tuple[float, float]]:
    if u == v:
        return [node_latlon(G, u)]
    return [node_latlon(G, n) for n in nx.shortest_path(G, u, v, weight="length")]


# ================================================================
# 4. ПОСТАНОВКА ЗАДАЧИ: остановки + матрицы
# ================================================================


@dataclass(frozen=True)
class Problem:
    nodes: list[int]  # узлы графа; nodes[0] — склад
    stops: pd.DataFrame  # node, lat, lon, addresses, approx (списки), n_orders
    distance: np.ndarray  # м, N×N
    drive: np.ndarray  # с, N×N — только езда
    service: np.ndarray  # с, N — стоянка в точке (service[0] = 0)

    @property
    def size(self) -> int:
        return len(self.nodes)

    def addresses(self, i: int) -> list[str]:
        """Адреса остановки; «(≈)» — дом не найден, точка приблизительная."""
        row = self.stops.iloc[i - 1]
        return [a + (" (≈)" if ap else "") for a, ap in zip(row["addresses"], row["approx"],
                                                             strict=True)]


def build_problem(G: nx.MultiDiGraph, df: pd.DataFrame, cfg: Config) -> Problem:
    depot_node = int(ox.distance.nearest_nodes(G, cfg.depot_lon, cfg.depot_lat))
    df = df.assign(node=[int(n) for n in ox.distance.nearest_nodes(G, df["lon"], df["lat"])])

    # Заказы на одном узле графа — одна остановка (раньше дубликаты удалялись и заказ терялся)
    stops = (
        df.groupby("node", sort=False)
        .agg(lat=("lat", "first"), lon=("lon", "first"), addresses=("address", list),
             approx=("approx", list))
        .reset_index()
    )
    stops["n_orders"] = stops["addresses"].map(len)
    if len(df) > len(stops):
        log.info("%d заказов совпали по узлу графа с другими — объединены в остановки",
                 len(df) - len(stops))

    nodes = [depot_node, *stops["node"].tolist()]
    distance = distance_matrix(G, nodes, cfg.detour_factor)
    drive = np.rint(distance / cfg.speed_ms).astype(np.int64)
    # стоянка на каждый заказ: несколько заказов в одном доме — дольше стоим
    service = np.concatenate([[0], stops["n_orders"].to_numpy() * cfg.stop_time]).astype(np.int64)
    log.info("Матрица %d×%d: макс. %.1f км, макс. езда %.0f мин",
             len(nodes), len(nodes), distance.max() / 1000, drive.max() / 60)
    return Problem(nodes, stops, distance, drive, service)


# ================================================================
# 5. ЧИСЛО КУРЬЕРОВ И ЗОНЫ
# ================================================================


def greedy_tour(members, cost: np.ndarray) -> list[int]:
    """Ближайший сосед от склада (0). Порядок без склада."""
    unvisited, order, cur = set(members), [], 0
    while unvisited:
        cur = min(unvisited, key=lambda j: (cost[cur, j], j))
        order.append(cur)
        unvisited.remove(cur)
    return order


def zone_load(members, p: Problem) -> int:
    """Оценка времени тура зоны (жадный обход, езда + стоянки)."""
    order = greedy_tour(members, p.drive)
    if not order:
        return 0
    path = [0, *order, 0]
    driving = sum(p.drive[a, b] for a, b in zip(path, path[1:], strict=False))
    return int(driving + p.service[order].sum())


def estimate_couriers(p: Problem, cfg: Config) -> int:
    total = zone_load(range(1, p.size), p)
    n = min(max(1, math.ceil(total / (cfg.max_shift * cfg.shift_reserve))), p.size - 1)
    log.info("Нагрузка одним туром: %.1f ч → курьеров: %d (смена %.1f ч, запас %.0f%%)",
             total / HOUR, n, cfg.max_shift / HOUR, (1 - cfg.shift_reserve) * 100)
    return n


def assign_zones(p: Problem, n_couriers: int, cfg: Config) -> np.ndarray:
    """Метка зоны для каждой остановки. KMeans — по км, а не по градусам:
    на широте Москвы градус долготы почти вдвое короче градуса широты."""
    lat, lon = p.stops["lat"].to_numpy(), p.stops["lon"].to_numpy()
    km = np.column_stack([
        (lon - lon.mean()) * 111.32 * math.cos(math.radians(lat.mean())),
        (lat - lat.mean()) * 110.57,
    ])
    labels = KMeans(n_clusters=min(n_couriers, len(km)), random_state=cfg.random_state,
                    n_init=20, max_iter=1000).fit_predict(km)

    # Балансировка: по одной точке из перегруженной зоны в самую свободную
    zones = range(int(labels.max()) + 1)
    loads = {c: zone_load(np.flatnonzero(labels == c) + 1, p) for c in zones}
    for _ in range(cfg.rebalance_max_moves):
        over = [c for c in zones if loads[c] > cfg.max_shift]
        under = [c for c in zones if loads[c] < cfg.max_shift * cfg.rebalance_target]
        if not over or not under:
            break
        src, dst = max(over, key=loads.__getitem__), min(under, key=loads.__getitem__)
        src_pts, dst_pts = np.flatnonzero(labels == src), np.flatnonzero(labels == dst)
        center = km[dst_pts].mean(axis=0) if len(dst_pts) else km.mean(axis=0)
        labels[src_pts[np.argmin(((km[src_pts] - center) ** 2).sum(axis=1))]] = dst
        for c in (src, dst):
            loads[c] = zone_load(np.flatnonzero(labels == c) + 1, p)
    return labels


# ================================================================
# 6. OR-TOOLS TSP ВНУТРИ ЗОНЫ И РАСПИСАНИЕ
# ================================================================


@dataclass(frozen=True)
class Route:
    courier: int
    stops: list[int]  # индексы остановок в порядке обхода (без склада)
    arrivals: list[int]  # время прибытия, с от полуночи
    finish: int  # возвращение на склад
    distance_m: int
    drive_s: int
    service_s: int
    n_orders: int

    @property
    def total_s(self) -> int:
        return self.drive_s + self.service_s


def solve_tsp(members: list[int], p: Problem, time_limit_s: int) -> list[int]:
    if len(members) <= 2:
        return greedy_tour(members, p.drive)

    local = [0, *members]
    # стоимость дуги = стоянка в точке отправления + езда; int() — OR-Tools не любит numpy
    cost = [[int(p.service[a] + p.drive[a, b]) for b in local] for a in local]
    manager = pywrapcp.RoutingIndexManager(len(local), 1, 0)
    model = pywrapcp.RoutingModel(manager)
    transit = model.RegisterTransitCallback(
        lambda i, j: cost[manager.IndexToNode(i)][manager.IndexToNode(j)]
    )
    model.SetArcCostEvaluatorOfAllVehicles(transit)
    # Жёсткий лимит смены не ставим: при превышении солвер вернул бы None.
    # Укладывается ли курьер — видно в отчёте.
    params = pywrapcp.DefaultRoutingSearchParameters()
    params.first_solution_strategy = routing_enums_pb2.FirstSolutionStrategy.PATH_CHEAPEST_ARC
    params.local_search_metaheuristic = (
        routing_enums_pb2.LocalSearchMetaheuristic.GUIDED_LOCAL_SEARCH
    )
    params.time_limit.seconds = time_limit_s

    solution = model.SolveWithParameters(params)
    if solution is None:
        log.warning("OR-Tools не нашёл решение — использую жадный обход")
        return greedy_tour(members, p.drive)

    order, i = [], solution.Value(model.NextVar(model.Start(0)))
    while not model.IsEnd(i):
        order.append(local[manager.IndexToNode(i)])
        i = solution.Value(model.NextVar(i))
    return order


def schedule(courier: int, order: list[int], p: Problem, cfg: Config) -> Route:
    """Прибытие = отъезд с предыдущей точки + езда; стоянка — уже после прибытия."""
    t, prev, arrivals, distance, drive = cfg.work_start, 0, [], 0, 0
    for stop in [*order, 0]:
        t += int(p.service[prev] + p.drive[prev, stop])
        distance += int(p.distance[prev, stop])
        drive += int(p.drive[prev, stop])
        if stop:
            arrivals.append(t)
        prev = stop
    return Route(
        courier=courier, stops=order, arrivals=arrivals, finish=t,
        distance_m=distance, drive_s=drive,
        service_s=int(p.service[order].sum()),
        n_orders=int(p.stops["n_orders"].iloc[[i - 1 for i in order]].sum()),
    )


def plan_routes(p: Problem, labels: np.ndarray, cfg: Config, progress=None) -> list[Route]:
    """progress(n, total) — после каждой зоны (OR-Tools думает solver_time_limit_s на зону)."""
    routes = []
    zones = sorted(set(labels.tolist()))
    for zone in zones:
        members = (np.flatnonzero(labels == zone) + 1).tolist()
        r = schedule(len(routes) + 1, solve_tsp(members, p, cfg.solver_time_limit_s), p, cfg)
        routes.append(r)
        log.info("Курьер %d: %d остановок, %.1f км, %.1f ч",
                 r.courier, len(r.stops), r.distance_m / 1000, r.total_s / HOUR)
        if progress:
            progress(len(routes), len(zones))
    return routes


# ================================================================
# 7. ОТЧЁТ
# ================================================================

RULE = "=" * 60


def render_report(p: Problem, routes: list[Route], cfg: Config, n_input: int) -> str:
    stats = pd.DataFrame([
        {
            "Курьер": r.courier,
            "Заказов": r.n_orders,
            "Остановок": len(r.stops),
            "Пробег, км": round(r.distance_m / 1000, 1),
            "В пути, ч": round(r.drive_s / HOUR, 1),
            "Стоянки, ч": round(r.service_s / HOUR, 1),
            "Итого, ч": round(r.total_s / HOUR, 1),
            "Финиш": hhmm(r.finish),
            "В смену": "да" if r.total_s <= cfg.max_shift else "НЕТ",
        }
        for r in routes
    ]).set_index("Курьер")
    delivered = int(stats["Заказов"].sum())
    fits = int((stats["В смену"] == "да").sum())

    lines = [
        f"ОТЧЁТ ПО ДОСТАВКЕ — {datetime.now():%d.%m.%Y %H:%M}", RULE, "",
        "ИТОГИ", RULE, stats.to_string(), RULE,
        f"Заказов в маршрутах : {delivered} / {n_input}"
        + ("" if delivered == n_input else f"  (не попали: {n_input - delivered}, см. лог)"),
        f"Общий пробег        : {stats['Пробег, км'].sum():.0f} км",
        f"Средний пробег      : {stats['Пробег, км'].mean():.1f} км/курьер",
        f"Укладываются в смену: {fits} / {len(routes)} курьеров",
    ]
    n_approx = int(p.stops["approx"].map(sum).sum())
    if n_approx:
        lines.append(f"Приблизительных адресов (≈): {n_approx} — дом не найден, проверьте точки")
    if fits < len(routes):
        lines.append("Есть превышения смены — увеличьте число курьеров: -n N")

    lines += ["", RULE, "ПУТЕВЫЕ ЛИСТЫ", RULE]
    for r in routes:
        lines += [
            "",
            f"Курьер {r.courier}  |  {r.n_orders} заказов  |  {r.distance_m / 1000:.1f} км"
            f"  |  финиш {hhmm(r.finish)}",
            f"  Старт: {cfg.depot_name} в {hhmm(cfg.work_start)}",
        ]
        for n, (stop, arrive) in enumerate(zip(r.stops, r.arrivals, strict=True), 1):
            addrs = p.addresses(stop)
            suffix = f"  [{len(addrs)} заказа]" if len(addrs) > 1 else ""
            lines.append(f"  {n:>2}. {hhmm(arrive)}  {'; '.join(addrs)}{suffix}")
        lines.append(f"  Возврат на склад в {hhmm(r.finish)}")
    return "\n".join(lines) + "\n"


# ================================================================
# 8. КАРТА
# ================================================================

COLORS = [
    "#e6194b", "#3cb44b", "#4363d8", "#f58231", "#911eb4",
    "#42d4f4", "#f032e6", "#469990", "#9a6324", "#808000",
    "#ff6b6b", "#51cf66", "#339af0", "#ffa94d", "#cc5de8",
    "#22b8cf", "#f06595", "#20c997", "#fab005", "#868e96",
]  # fmt: skip


class NoAttributionPrefix(MacroElement):
    """attributionControl.setPrefix(false) — рендерится после создания карты."""

    _template = Template(
        "{% macro script(this, kwargs) %}"
        "{{ this._parent.get_name() }}.attributionControl.setPrefix(false);"
        "{% endmacro %}"
    )


def build_map(G: nx.MultiDiGraph, p: Problem, routes: list[Route], cfg: Config) -> folium.Map:
    depot = (cfg.depot_lat, cfg.depot_lon)
    m = folium.Map(location=depot, zoom_start=11, tiles="OpenStreetMap")
    # Убираем префикс атрибуции «Leaflet» вместе с флагом; «© OpenStreetMap» остаётся —
    # её требует лицензия тайлов. CSS — запасной вариант, если скрипт не отработает.
    m.get_root().header.add_child(folium.Element(
        "<style>.leaflet-attribution-flag{display:none!important}</style>"
    ))
    m.add_child(NoAttributionPrefix())
    folium.Marker(
        depot,
        popup=f"<b>{escape(cfg.depot_name)}</b>",
        tooltip=f"Склад — старт в {hhmm(cfg.work_start)}",
        icon=folium.Icon(color="red", icon="home", prefix="fa"),
    ).add_to(m)

    for r in routes:
        color = COLORS[(r.courier - 1) % len(COLORS)]
        label = (f"Курьер {r.courier} — {r.n_orders} заказов, "
                 f"{r.distance_m / 1000:.1f} км, до {hhmm(r.finish)}")
        layer = folium.FeatureGroup(name=label).add_to(m)

        path = [0, *r.stops, 0]
        for a, b in zip(path, path[1:], strict=False):
            folium.PolyLine(path_latlon(G, p.nodes[a], p.nodes[b]),
                            color=color, weight=4, opacity=0.75, tooltip=label).add_to(layer)

        for n, (stop, arrive) in enumerate(zip(r.stops, r.arrivals, strict=True), 1):
            addrs = [escape(a) for a in p.addresses(stop)]
            folium.CircleMarker(
                node_latlon(G, p.nodes[stop]),
                radius=7, color="white", weight=2, fill=True, fill_color=color, fill_opacity=1.0,
                tooltip=f"К{r.courier} · {hhmm(arrive)} · {addrs[0][:30]}",
                popup=folium.Popup(
                    f"<b>Курьер {r.courier}</b><br>Остановка {n}<br>"
                    f"Прибытие: {hhmm(arrive)}<br>" + "<br>".join(addrs),
                    max_width=300,
                ),
            ).add_to(layer)

    folium.LayerControl(collapsed=False).add_to(m)  # легенда + включение/выключение курьеров
    return m


# ================================================================
# 9. ЗАПУСК
# ================================================================


def run(cfg: Config) -> str:
    raw = read_deliveries(cfg.input_csv)
    log.info("Загружено заказов: %d", len(raw))
    df = geocode_missing(raw, cfg)
    if df.empty:
        raise InputDataError("Нет ни одного адреса с координатами — проверьте CSV")

    G = load_road_graph(cfg.graph_path)
    problem = build_problem(G, df, cfg)
    n_couriers = cfg.n_couriers or estimate_couriers(problem, cfg)
    routes = plan_routes(problem, assign_zones(problem, n_couriers, cfg), cfg)
    report = render_report(problem, routes, cfg, n_input=len(raw))

    cfg.output_dir.mkdir(parents=True, exist_ok=True)
    report_path = cfg.output_dir / "report.txt"
    map_path = cfg.output_dir / "moscow_delivery.html"
    report_path.write_text(report, encoding="utf-8")
    route_map = build_map(G, problem, routes, cfg)
    route_map.save(str(map_path))
    log.info("Отчёт → %s, карта → %s", report_path, map_path)

    if cfg.pages_dir is not None:
        # GitHub Pages: Settings → Pages → Deploy from a branch → master, /docs
        cfg.pages_dir.mkdir(parents=True, exist_ok=True)
        route_map.save(str(cfg.pages_dir / "index.html"))
        (cfg.pages_dir / ".nojekyll").touch()  # отдавать файлы как есть, без Jekyll
        log.info("GitHub Pages → %s", cfg.pages_dir / "index.html")
    return report


def parse_args(argv: list[str] | None = None) -> Config:
    d = Config()

    def hhmm_arg(value: str) -> int:
        try:
            h, m = value.split(":")
            return int(h) * HOUR + int(m) * 60
        except ValueError as exc:
            raise argparse.ArgumentTypeError(f"ожидается ЧЧ:ММ, получено {value!r}") from exc

    ap = argparse.ArgumentParser(description="Маршруты развозки по графу дорог")
    ap.add_argument("-i", "--input", dest="input_csv", type=Path, default=d.input_csv,
                    help="CSV с колонкой address (опц. lat, lon)")
    ap.add_argument("-g", "--graph", dest="graph_path", type=Path, default=d.graph_path)
    ap.add_argument("--compact", action="store_true",
                    help="сжать граф -g в компактный .pkl.gz (для GitHub и облака) и выйти")
    ap.add_argument("-o", "--output-dir", type=Path, default=d.output_dir)
    ap.add_argument("--pages-dir", type=Path, default=d.pages_dir,
                    help="куда положить index.html для GitHub Pages (по умолчанию docs)")
    ap.add_argument("--no-pages", dest="pages_dir", action="store_const", const=None,
                    help="не писать карту для GitHub Pages")
    ap.add_argument("--geocode-cache", type=Path, default=d.geocode_cache)
    ap.add_argument("--manual-coords", type=Path, default=d.manual_coords,
                    help="CSV с ручными координатами спорных адресов")
    ap.add_argument("--depot", nargs=2, type=float, metavar=("LAT", "LON"),
                    default=(d.depot_lat, d.depot_lon))
    ap.add_argument("--depot-name", default=d.depot_name)
    ap.add_argument("--start", dest="work_start", type=hhmm_arg, default=d.work_start,
                    help="начало смены, ЧЧ:ММ (по умолчанию 08:00)")
    ap.add_argument("--end", dest="work_end", type=hhmm_arg, default=d.work_end,
                    help="конец смены, ЧЧ:ММ (по умолчанию 19:00)")
    ap.add_argument("--speed", dest="avg_speed_kmh", type=float, default=d.avg_speed_kmh,
                    help="средняя скорость, км/ч")
    ap.add_argument("--stop-min", type=float, default=d.stop_time / 60, help="минут на заказ")
    ap.add_argument("-n", "--couriers", dest="n_couriers", type=int, default=None,
                    help="число курьеров (по умолчанию — авторасчёт)")
    ap.add_argument("--time-limit", dest="solver_time_limit_s", type=int,
                    default=d.solver_time_limit_s, help="секунд OR-Tools на зону")
    ap.add_argument("-v", "--verbose", action="store_true")
    args = ap.parse_args(argv)

    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(message)s", datefmt="%H:%M:%S")
    if not args.verbose:  # библиотеки слишком болтливы на INFO
        for name in ("osmnx", "urllib3", "geopy"):
            logging.getLogger(name).setLevel(logging.WARNING)

    known = {f.name for f in fields(Config)}
    overrides = {k: v for k, v in vars(args).items() if k in known}
    overrides["depot_lat"], overrides["depot_lon"] = args.depot
    overrides["stop_time"] = round(args.stop_min * 60)
    try:
        return replace(d, **overrides)
    except ValueError as exc:
        ap.error(str(exc))


def main(argv: list[str] | None = None) -> int:
    cfg = parse_args(argv)
    try:
        if "--compact" in (sys.argv[1:] if argv is None else argv):
            save_compact_graph(cfg.graph_path)
            return 0
        report = run(cfg)
    except InputDataError as exc:
        log.error("%s", exc)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
