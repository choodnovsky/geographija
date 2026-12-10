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
import logging
import math
import re
import sys
from dataclasses import dataclass, fields, replace
from datetime import datetime
from html import escape
from pathlib import Path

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
    graph_path: Path = Path("graph/moscow.graphml")
    output_dir: Path = Path("result")
    geocode_cache: Path = Path("cache/geocode.csv")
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


def read_deliveries(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise InputDataError(
            f"Файл {path} не найден. Нужен CSV с колонкой 'address', например:\n"
            "address\nМосква ул. Тверская 1"
        )
    df = pd.read_csv(path, encoding="utf-8-sig")  # utf-8-sig — на случай BOM от Excel
    df.columns = [str(c).strip().lower() for c in df.columns]
    if "address" not in df.columns:
        raise InputDataError(f"В {path} нет колонки 'address' (есть: {list(df.columns)})")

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


def geocode_one(address: str, geocode, cfg: Config) -> tuple[float, float, bool] | None:
    """Структурированный запрос (улица + дом отдельно), из кандидатов — тот,
    у которого совпал номер дома. Иначе — свободный запрос. exact=False,
    если дом не подтверждён и точка, скорее всего, где-то на улице."""
    opts = dict(country_codes="ru", viewbox=MOSCOW_VIEWBOX, bounded=True,
                addressdetails=True, exactly_one=False, limit=5)
    parsed = parse_address(address, cfg.city)
    candidates = []
    if parsed:
        street, house = parsed
        candidates = geocode({"street": f"{house} {street}", "city": cfg.city}, **opts) or []
        for loc in candidates:
            found = loc.raw.get("address", {}).get("house_number", "")
            if norm_house(found) == norm_house(house):
                return loc.latitude, loc.longitude, True
        free_query = f"{street} {house}, {cfg.city}"
    else:
        free_query = address if cfg.city.lower() in address.lower() else f"{cfg.city}, {address}"
    if not candidates:
        candidates = geocode(free_query, **opts) or []
    if not candidates:
        return None
    return candidates[0].latitude, candidates[0].longitude, False


def geocode_missing(df: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """Заполняет пустые lat/lon через Nominatim. Найденное сохраняется в кэш.
    Колонка approx — адрес найден неточно (дом не подтверждён)."""
    df = df.copy()
    df["approx"] = False
    missing = df["lat"].isna() | df["lon"].isna()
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
                    try:
                        found = geocode_one(address, geocode, cfg)
                    except Exception as exc:  # сетевые ошибки не должны ронять весь прогон
                        log.warning("[%d/%d] ошибка геокодинга %r: %s", n, len(todo), address, exc)
                        continue
                    if found is None:
                        log.warning("[%d/%d] адрес не найден: %s", n, len(todo), address)
                        continue
                    lat, lon, exact = found
                    cache[address] = (round(lat, 6), round(lon, 6), exact)
                    if not exact:
                        log.warning("[%d/%d] дом не найден, точка приблизительная: %s",
                                    n, len(todo), address)
            finally:
                save_geocode_cache(cfg.geocode_cache, cache)  # прогресс не теряется при Ctrl+C

        addresses = df.loc[missing, "address"]
        df.loc[missing, "lat"] = addresses.map({a: c[0] for a, c in cache.items()})
        df.loc[missing, "lon"] = addresses.map({a: c[1] for a, c in cache.items()})
        df.loc[missing, "approx"] = addresses.map(
            {a: not c[2] for a, c in cache.items()}
        ).fillna(False).astype(bool)

    bad = df["lat"].isna() | df["lon"].isna()
    if bad.any():
        log.warning("Отброшено %d адресов без координат: %s",
                    int(bad.sum()), "; ".join(df.loc[bad, "address"]))
    if df["approx"].any():
        log.warning("Приблизительных адресов: %d (дом не найден) — проверьте или задайте lat/lon",
                    int(df["approx"].sum()))
    return df[~bad].reset_index(drop=True)


# ================================================================
# 3. ГРАФ ДОРОГ
# ================================================================


def load_road_graph(path: Path) -> nx.MultiDiGraph:
    """Наибольшая сильно связная компонента — между любыми узлами есть путь."""
    if not path.exists():
        raise InputDataError(
            f"Граф {path} не найден. Скачайте его один раз:\n"
            "  python -c \"import osmnx as ox; ox.save_graphml(ox.graph_from_place("
            f"'Moscow, Russia', network_type='drive'), '{path}')\""
        )
    G = ox.load_graphml(path)
    n_before = len(G)
    G = ox.truncate.largest_component(G, strongly=True)
    log.info("Граф: %d узлов, %d рёбер (отброшено несвязных узлов: %d)",
             len(G), G.number_of_edges(), n_before - len(G))
    return G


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


def plan_routes(p: Problem, labels: np.ndarray, cfg: Config) -> list[Route]:
    routes = []
    for zone in sorted(set(labels.tolist())):
        members = (np.flatnonzero(labels == zone) + 1).tolist()
        r = schedule(len(routes) + 1, solve_tsp(members, p, cfg.solver_time_limit_s), p, cfg)
        routes.append(r)
        log.info("Курьер %d: %d остановок, %.1f км, %.1f ч",
                 r.courier, len(r.stops), r.distance_m / 1000, r.total_s / HOUR)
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
    ap.add_argument("-o", "--output-dir", type=Path, default=d.output_dir)
    ap.add_argument("--pages-dir", type=Path, default=d.pages_dir,
                    help="куда положить index.html для GitHub Pages (по умолчанию docs)")
    ap.add_argument("--no-pages", dest="pages_dir", action="store_const", const=None,
                    help="не писать карту для GitHub Pages")
    ap.add_argument("--geocode-cache", type=Path, default=d.geocode_cache)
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
        report = run(cfg)
    except InputDataError as exc:
        log.error("%s", exc)
        return 1
    print(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
