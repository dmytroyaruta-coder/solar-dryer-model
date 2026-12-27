from __future__ import annotations

import os
import re
from collections import namedtuple
from datetime import date, datetime, time, timedelta
from io import BytesIO
from typing import Any
from urllib.parse import parse_qs, urlparse
from zoneinfo import ZoneInfo

import pandas as pd
import requests
import streamlit as st
from timezonefinder import TimezoneFinder


NASA_POWER_URL = "https://power.larc.nasa.gov/api/temporal/hourly/point"
OPEN_METEO_URL = "https://api.open-meteo.com/v1/forecast"

NASA_PARAMETERS: dict[str, str] = {
    "ALLSKY_SFC_SW_DWN": "Сумарне короткохвильове випромінювання на горизонтальну поверхню",
    "ALLSKY_SFC_SW_DNI": "Пряма нормальна складова сонячного випромінювання",
    "ALLSKY_SFC_SW_DIFF": "Розсіяна складова сонячного випромінювання",
    "T2M": "Температура повітря на висоті 2 м",
    "RH2M": "Відносна вологість повітря на висоті 2 м",
    "T2MDEW": "Температура точки роси на висоті 2 м",
    "WS10M": "Швидкість вітру на висоті 10 м",
    "PS": "Атмосферний тиск біля поверхні",
}

SOLAR_COLUMNS = [
    "ALLSKY_SFC_SW_DWN",
    "ALLSKY_SFC_SW_DNI",
    "ALLSKY_SFC_SW_DIFF",
]

METEO_COLUMNS = [
    "T2M",
    "RH2M",
    "T2MDEW",
    "WS10M",
    "PS",
]

# ---- Матеріали: у кожного продукту своя кінетика, ізотерма й властивості ----
MATERIALS = {
    'wheat': dict(key='wheat', model='Page', t=(10.0, 50.0), rh=(20.0, 60.0), v=(0.15, 1.00), rh_text='20–60 %',
                  osw=(0.129, -6.460e-4, 2.944), osw_t=(10.0, 50.0), osw_rh=(5.7, 86.8), x_max=0.297, cp=1.550, spread=2.0,
                  de=0.00449, rho=1351.4),
    'apple': dict(key='apple', model='Midilli', t=(40.0, 80.0), rh=(0.0, 40.0), v=(0.50, 2.00), rh_text='до 40 %',
                  osw=(0.1928, -1.920e-3, 1.397), osw_t=(40.0, 70.0), osw_rh=(5.3, 89.1), x_max=6.4, cp=1.62, spread=8.0,
                  rho=840.0, slice_d=0.06, slice_mm=5.0, slice_range=(2.0, 6.0),
                  tau0=148.5, ea=26.26, v_exp=0.091, l_exp=1.054, n0=1.023, n_l=0.122, n_t=0.0489, beta=0.00205,
                  rh0=20.0, rh_exp=0.53),
}
# Streamlit виконує скрипт кожного сеансу у власному просторі імен, тому ця змінна не спільна для користувачів.
MAT = dict(MATERIALS['wheat'])


def material_key(product) -> str:
    """Визначає набір формул за рядком довідника."""
    text = f"{product.get('product_id', '')} {product.get('product_name_uk', '')}".lower()
    return 'apple' if ('ябл' in text or 'apple' in text) else 'wheat'


# Дані яблук, уточнені за статтями. Діють, доки в Google Sheets рядок не має статусу «перевірено».
APPLE_REFERENCE = {
    'product_form': 'скибки завтовшки 5 мм', 'final_moisture_pct': 12.0,
    'target_drying_temp_c': 45.0, 'working_temp_min_c': 40.0, 'working_temp_max_c': 60.0, 'max_product_temp_c': 60.0,
    'recommended_air_velocity_m_s': 0.15, 'layer_thickness_m': 0.005, 'specific_heat_dry_kj_kg_k': 1.62,
    'data_status': 'за літературою', 'source_title': 'Meisami-asl, Rafiee et al. (2009), CIGR Ejournal XI, 1185; Toujani et al. (2012), J. Food Sci. Eng. 2, 314–325',
    'source_url': 'https://cigrjournal.org',
    'notes': 'Кінетика — сорт Golab, ізотерма — Golden Delicious. Для свого сорту потрібен контрольний дослід.',
}


def apply_product_reference(df: pd.DataFrame) -> pd.DataFrame:
    """Замінює попередні дані яблук літературними; перевірені користувачем рядки не змінює."""
    result = df.copy()
    for i, row in result.iterrows():
        if material_key(row) != 'apple' or str(row['data_status']).strip().lower() in {'перевірено', 'verified'}:
            continue
        for name, value in APPLE_REFERENCE.items():
            if name not in result.columns:
                result[name] = None
            if isinstance(value, str) or result[name].dtype == object:
                result[name] = result[name].astype(object)
            else:
                result[name] = result[name].astype(float)
            result.at[i, name] = value
    return result


def apple_tau_n(t_c, rh_pct, v, mat=None):
    """Формули 12.3я–12.4я: характерний час τ, хв, і показник n."""
    import math
    m = mat or MAT
    length = m['slice_mm'] / 5.0
    tau = (m['tau0'] * math.exp(m['ea'] / 8.314e-3 * (1.0 / (t_c + 273.15) - 1.0 / 323.15)) * v ** (-m['v_exp'])
           * length ** m['l_exp'] * max(1.0, rh_pct / m['rh0']) ** m['rh_exp'])
    n = m['n0'] - m['n_l'] * math.log(length) + m['n_t'] * (t_c - 50.0) / 10.0
    return tau, n


def apple_mr(u, n, beta):
    """Midilli et al. з a = 1: MR = exp(−uⁿ) − βu, u = t/τ."""
    import math
    return math.exp(-u ** n) - beta * u if u > 0 else 1.0


def apple_u(mr, n, beta):
    """Еквівалентний безрозмірний час, за якого крива Midilli дає задане MR."""
    import math
    if mr >= 1.0:
        return 0.0
    u = (-math.log(max(mr, 1e-9))) ** (1.0 / n)
    lo, hi = 0.0, max(u, 1e-12)
    for _ in range(60):
        f = apple_mr(u, n, beta) - mr
        if f > 0:
            lo = u
        else:
            hi = u
        slope = -n * u ** (n - 1.0) * math.exp(-u ** n) - beta
        new = u - f / slope
        new = new if lo < new < hi else 0.5 * (lo + hi)
        if abs(new - u) <= 1e-12 * max(1.0, u):
            return new
        u = new
    return u


def apple_step(x, x0, xeq, t_c, rh_pct, v, dt_min, k_scale=1.0, mat=None):
    """Вологовміст наприкінці кроку за моделлю Midilli з еквівалентним часом."""
    m = mat or MAT
    if x <= xeq + 1e-9:
        return x
    tau, n = apple_tau_n(t_c, rh_pct, v, m)
    u = apple_u(min(1.0, (x - xeq) / (x0 - xeq)), n, m['beta'])
    return xeq + (x0 - xeq) * max(0.0, apple_mr(u + dt_min * k_scale / tau, n, m['beta']))


def apple_surface_m2(fresh_mass_kg, mat=None):
    """Дві поверхні скибок, м²."""
    m = mat or MAT
    return 2.0 * fresh_mass_kg / (m['rho'] * m['slice_mm'] / 1000.0)


def apple_heat_coefficient(v, t_c, mat=None):
    """h плоскої скибки, Вт/(м²·К)."""
    return flat_plate_h(v, (mat or MAT)['slice_d'], t_c)


def apple_zone_evaporation(dm_kin, x, tg, t_air, w_air, pk, ua, mda, c0, dt):
    """Випаровування за крок, кг: менше з кінетики та зовнішнього масообміну; T скибок — з неявного балансу."""
    import math
    cpz = 1.006 + 1.86 * w_air
    kk = mda * cpz * (1 - math.exp(-ua / (mda * cpz)))

    def evap(tp):
        w_surf = moist_w(tp, 100.0 * min(0.999, oswin_water_activity(x, tp)), pk)
        return min(dm_kin, max(0.0, ua / 1.006 * (w_surf - w_air)) * dt)

    lo, hi = min(t_air, tg) - 40.0, max(t_air, tg)
    for _ in range(28):
        mid = 0.5 * (lo + hi)
        if c0 / dt * (mid - tg) - kk * (t_air - mid) + evap(mid) / dt * (2501.0 - 2.326 * mid) > 0:
            hi = mid
        else:
            lo = mid
    return evap(0.5 * (lo + hi))


def apple_in_domain(t_c, rh_pct, v, mat=None) -> bool:
    m = mat or MAT
    return (m['t'][0] - 1e-9 <= t_c <= m['t'][1] and rh_pct <= m['rh'][1] and m['v'][0] - 1e-9 <= v <= m['v'][1]
            and m['slice_range'][0] - 1e-9 <= m['slice_mm'] <= m['slice_range'][1] + 1e-9)


REQUIRED_PRODUCT_COLUMNS = {
    "product_id",
    "product_name_uk",
    "product_form",
    "moisture_basis",
    "initial_moisture_pct",
    "final_moisture_pct",
    "target_drying_temp_c",
    "working_temp_min_c",
    "working_temp_max_c",
    "max_product_temp_c",
    "night_control_mode",
    "dew_point_margin_c",
    "data_status",
    "source_title",
    "source_url",
    "notes",
}

NUMERIC_PRODUCT_COLUMNS = [
    "initial_moisture_pct",
    "final_moisture_pct",
    "target_drying_temp_c",
    "working_temp_min_c",
    "working_temp_max_c",
    "max_product_temp_c",
    "dew_point_margin_c",
    "recommended_air_velocity_m_s",
    "layer_thickness_m",
    "specific_heat_dry_kj_kg_k",
    "bulk_density_kg_m3",
]


def get_products_sheet_url() -> str:
    """Читає URL Google Sheets зі Streamlit Secrets або змінної середовища."""
    try:
        url = str(st.secrets["PRODUCTS_SHEET_URL"]).strip()
    except (KeyError, FileNotFoundError):
        url = os.getenv("PRODUCTS_SHEET_URL", "").strip()

    if not url:
        raise RuntimeError(
            "Не задано PRODUCTS_SHEET_URL. Додайте його в Secrets "
            "застосунку Streamlit Community Cloud."
        )
    return url


def google_sheet_to_csv_url(sheet_url: str) -> str:
    """Перетворює публічне посилання Google Sheets на CSV URL."""
    sheet_url = sheet_url.strip()

    if "output=csv" in sheet_url or "export?format=csv" in sheet_url:
        return sheet_url

    if "/spreadsheets/d/e/" in sheet_url and "/pub" in sheet_url:
        separator = "&" if "?" in sheet_url else "?"
        return f"{sheet_url}{separator}output=csv"

    match = re.search(r"/spreadsheets/d/([a-zA-Z0-9_-]+)", sheet_url)
    if not match:
        raise ValueError(
            "Не вдалося визначити ідентифікатор Google-таблиці."
        )

    sheet_id = match.group(1)
    parsed = urlparse(sheet_url)
    gid = (
        parse_qs(parsed.query).get("gid", [None])[0]
        or parse_qs(parsed.fragment).get("gid", [None])[0]
        or "0"
    )

    return (
        f"https://docs.google.com/spreadsheets/d/{sheet_id}"
        f"/export?format=csv&gid={gid}"
    )


def validate_product_table(df: pd.DataFrame) -> pd.DataFrame:
    """Перевіряє структуру і логічну узгодженість довідника продуктів."""
    missing = REQUIRED_PRODUCT_COLUMNS - set(df.columns)
    if missing:
        raise ValueError(
            "У Google-таблиці відсутні обов'язкові стовпці: "
            + ", ".join(sorted(missing))
        )

    result = df.copy()

    for column in NUMERIC_PRODUCT_COLUMNS:
        if column in result.columns:
            result[column] = pd.to_numeric(
                result[column],
                errors="coerce",
            )

    if result["product_id"].duplicated().any():
        raise ValueError("Стовпець product_id містить повтори.")

    if result["product_name_uk"].duplicated().any():
        raise ValueError("Стовпець product_name_uk містить повтори.")

    invalid_moisture = (
        result["initial_moisture_pct"].isna()
        | result["final_moisture_pct"].isna()
        | (result["initial_moisture_pct"] <= 0)
        | (result["initial_moisture_pct"] >= 100)
        | (result["final_moisture_pct"] < 0)
        | (result["final_moisture_pct"] >= 100)
        | (
            result["initial_moisture_pct"]
            <= result["final_moisture_pct"]
        )
    )
    if invalid_moisture.any():
        bad = result.loc[
            invalid_moisture,
            "product_name_uk",
        ].tolist()
        raise ValueError(
            "Некоректні значення вологості для: "
            + ", ".join(map(str, bad))
        )

    invalid_temperature = (
        result["target_drying_temp_c"].isna()
        | result["working_temp_min_c"].isna()
        | result["working_temp_max_c"].isna()
        | (
            result["target_drying_temp_c"]
            < result["working_temp_min_c"]
        )
        | (
            result["target_drying_temp_c"]
            > result["working_temp_max_c"]
        )
    )
    if invalid_temperature.any():
        bad = result.loc[
            invalid_temperature,
            "product_name_uk",
        ].tolist()
        raise ValueError(
            "Цільова температура поза робочим діапазоном для: "
            + ", ".join(map(str, bad))
        )

    return result.sort_values("product_name_uk").reset_index(drop=True)


@st.cache_data(ttl=300, show_spinner=False)
def load_products(sheet_url: str) -> pd.DataFrame:
    """Завантажує довідник продуктів із публічної Google-таблиці."""
    csv_url = google_sheet_to_csv_url(sheet_url)

    try:
        response = requests.get(csv_url, timeout=45)
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            "Не вдалося завантажити Google-таблицю. Перевірте, що аркуш "
            "опублікований у форматі CSV та доступний без авторизації."
        ) from exc

    try:
        df = pd.read_csv(BytesIO(response.content))
    except Exception as exc:
        raise RuntimeError(
            "Отриману відповідь не вдалося прочитати як CSV."
        ) from exc

    return validate_product_table(df)


def calculate_mass_balance(
    mass_kg: float,
    initial_moisture_pct: float,
    final_moisture_pct: float,
) -> dict[str, float]:
    """Масовий баланс для вологості на вологій основі."""
    w0 = initial_moisture_pct / 100.0
    wf = final_moisture_pct / 100.0

    dry_matter = mass_kg * (1.0 - w0)
    initial_water = mass_kg * w0
    final_mass = dry_matter / (1.0 - wf)
    final_water = final_mass * wf
    water_to_remove = initial_water - final_water

    return {
        "dry_matter_kg": dry_matter,
        "initial_water_kg": initial_water,
        "final_mass_kg": final_mass,
        "final_water_kg": final_water,
        "water_to_remove_kg": water_to_remove,
        "initial_dry_basis": w0 / (1.0 - w0),
        "final_dry_basis": wf / (1.0 - wf),
    }


def infer_timezone(latitude: float, longitude: float) -> str:
    """Визначає часовий пояс за координатами."""
    result = TimezoneFinder().timezone_at(
        lat=float(latitude),
        lng=float(longitude),
    )
    return result or "UTC"


def combine_local_datetime(
    selected_date: date,
    selected_time: time,
    timezone_name: str,
) -> datetime:
    """Формує локальний datetime із заданим часовим поясом."""
    return datetime.combine(
        selected_date,
        selected_time,
        tzinfo=ZoneInfo(timezone_name),
    )


def is_day_mode(
    timestamp: pd.Timestamp,
    day_start: time,
    day_end: time,
) -> bool:
    """
    Визначає режим роботи за локальним часом.
    Підтримує також інтервал, що перетинає опівніч.
    """
    current = timestamp.timetz().replace(tzinfo=None)

    if day_start < day_end:
        return day_start <= current < day_end

    return current >= day_start or current < day_end


SunDay = namedtuple("SunDay", "g_on tail_h")  # денний режим за сонцем: поріг, Вт/м², і час після сонця, год


def day_flags(index, hourly, day_start, day_end) -> list:
    """
    Денні інтервали ряду. Якщо day_start — SunDay, діє формула 35.6: день триває, доки за останні tail_h годин
    горизонтальна опроміненість хоч раз була не меншою за g_on. Інакше межі задано годинником.
    """
    index = pd.DatetimeIndex(index)
    if not isinstance(day_start, SunDay):
        return [is_day_mode(t, day_start, day_end) for t in index]
    step = index[1] - index[0] if len(index) > 1 else pd.Timedelta(minutes=10)
    back = round(pd.Timedelta(hours=float(day_start.tail_h)) / step)
    grid = pd.date_range(end=index[-1], periods=len(index) + back, freq=step)
    sun = pd.to_numeric(hourly["ALLSKY_SFC_SW_DWN"], errors="coerce")
    on = (sun.reindex(sun.index.union(grid)).ffill().reindex(grid) >= float(day_start.g_on)).astype(float)
    return [bool(x) for x in on.rolling(back + 1, min_periods=1).max().iloc[back:]]


def day_names(flags) -> list:
    return ["Денний режим" if x else "Нічний режим" for x in flags]


def day_windows_text(modes: pd.Series) -> str:
    """Межі денного режиму за добами: «01.09 08:00–20:00»."""
    day, out = modes.eq("Денний режим"), []
    step = modes.index[1] - modes.index[0]
    for _, x in day.groupby((day != day.shift()).cumsum()):
        if x.iloc[0]:
            out.append(f"{x.index[0]:%d.%m %H:%M}–{x.index[-1] + step:%H:%M}")
    return "; ".join(out) or "сонця не вистачає"


def sun_modes_loaded(timeline: pd.DataFrame, day_start):
    """Режими із завантаженого ряду погоди, якщо він відповідає цій часовій шкалі; None — погоди ще немає або межі задано годинником."""
    w = st.session_state.get("weather_model")
    if not isinstance(day_start, SunDay) or w is None or len(w) != len(timeline):
        return None
    same = w.index[0].replace(tzinfo=None) == timeline.index[0].replace(tzinfo=None) and w.index[-1].replace(tzinfo=None) == timeline.index[-1].replace(tzinfo=None)
    return w["operating_mode"].to_numpy() if same else None


def build_process_timeline(
    start_local: datetime,
    duration_hours: float,
    step_minutes: int,
    day_start: time,
    day_end: time,
) -> pd.DataFrame:
    """
    Формує часову шкалу моделі.
    Кожний рядок відповідає початку розрахункового інтервалу.
    """
    duration_minutes = round(duration_hours * 60)

    if duration_minutes <= 0:
        raise ValueError("Тривалість процесу повинна бути більшою за нуль.")

    if duration_minutes % step_minutes != 0:
        raise ValueError(
            "Тривалість процесу повинна ділитися на часовий крок без остачі."
        )

    intervals = duration_minutes // step_minutes
    end_local = start_local + timedelta(minutes=duration_minutes)

    index = pd.date_range(
        start=start_local,
        periods=intervals,
        freq=f"{step_minutes}min",
    )

    timeline = pd.DataFrame(index=index)
    timeline.index.name = "time_local"

    timeline["operating_mode"] = [
        "Денний режим"
        if is_day_mode(ts, day_start, day_end)
        else "Нічний режим"
        for ts in timeline.index
    ]

    timeline["interval_minutes"] = step_minutes
    timeline["elapsed_hours"] = (
        (timeline.index - timeline.index[0])
        .total_seconds()
        / 3600
    )

    timeline.attrs["start_local"] = start_local
    timeline.attrs["end_local"] = end_local
    timeline.attrs["duration_hours"] = duration_hours
    timeline.attrs["step_minutes"] = step_minutes
    timeline.attrs["intervals"] = intervals

    return timeline


LOADS_MAX_DAYS = 14


def process_batch_estimate_h(product, velocity: float, thickness_m: float) -> float:
    """Попередня оцінка часу сушіння однієї партії за кінетикою тонкого шару, год. Лише для вибору довжини ряду погоди."""
    import math
    t = float(product['target_drying_temp_c'])
    w0, w1 = float(product['initial_moisture_pct']) / 100, float(product['final_moisture_pct']) / 100
    x0, xt = w0 / (1 - w0), w1 / (1 - w1)
    xeq = float(equilibrium_moisture_oswin_scalar(t, 20.0)[0])
    if not xeq < xt < x0:
        return 12.0
    mr = (xt - xeq) / (x0 - xeq)
    if MAT['key'] == 'apple':
        m = dict(MAT, slice_mm=1000.0 * thickness_m)
        tau, n = apple_tau_n(t, 20.0, velocity, m)
        return tau * apple_u(mr, n, m['beta']) / 60.0
    k = float(page_k_scalar_wheat_pionier(t, 20.0, velocity)[0])
    return (-math.log(mr) / k) ** (1 / 0.784) / 60.0 if k > 0 else 12.0


def process_auto_hours(start_local: datetime, step_minutes: int, day_start: time, day_end: time, need_h: float) -> float:
    """Довжина ряду для однієї партії: до кінця денного режиму тієї доби, коли партія встигає висохнути; не менше ніж одна ніч і наступний день."""
    active, night, was_day = 0.0, False, False
    for i in range(LOADS_MAX_DAYS * 1440 // step_minutes):
        day = is_day_mode(pd.Timestamp(start_local + timedelta(minutes=i * step_minutes)), day_start, day_end)
        if was_day and not day and night and active >= need_h:
            return i * step_minutes / 60
        active += step_minutes / 60 if day else 0.0
        night, was_day = night or not day, day
    return 36.0


def summarize_process_timeline(
    timeline: pd.DataFrame,
    step_minutes: int,
) -> dict[str, float]:
    """Обчислює тривалість денного та нічного режимів."""
    day_intervals = int(
        (timeline["operating_mode"] == "Денний режим").sum()
    )
    night_intervals = int(
        (timeline["operating_mode"] == "Нічний режим").sum()
    )

    return {
        "intervals": len(timeline),
        "day_intervals": day_intervals,
        "night_intervals": night_intervals,
        "day_hours": day_intervals * step_minutes / 60,
        "night_hours": night_intervals * step_minutes / 60,
    }


@st.cache_data(ttl=86400, show_spinner=False)
def fetch_nasa_power(
    latitude: float,
    longitude: float,
    start_local_iso: str,
    end_local_iso: str,
    timezone_name: str,
) -> tuple[pd.DataFrame, str, str, dict[str, Any]]:
    """Завантажує погодинні дані NASA POWER напряму через API."""
    latitude = float(latitude)
    longitude = float(longitude)

    if not -90 <= latitude <= 90:
        raise ValueError("Широта повинна бути в межах від -90 до 90°.")
    if not -180 <= longitude <= 180:
        raise ValueError("Довгота повинна бути в межах від -180 до 180°.")

    start_local = datetime.fromisoformat(start_local_iso)
    end_local = datetime.fromisoformat(end_local_iso)

    start_utc = start_local.astimezone(ZoneInfo("UTC"))
    end_utc = end_local.astimezone(ZoneInfo("UTC"))

    # NASA POWER приймає календарні дати, тому завантажуємо повні доби,
    # які перекривають потрібний локальний інтервал.
    query = {
        "parameters": ",".join(NASA_PARAMETERS.keys()),
        "community": "RE",
        "latitude": latitude,
        "longitude": longitude,
        "start": start_utc.strftime("%Y%m%d"),
        "end": end_utc.strftime("%Y%m%d"),
        "format": "JSON",
        "time-standard": "UTC",
    }

    try:
        response = requests.get(
            NASA_POWER_URL,
            params=query,
            timeout=90,
        )
        response.raise_for_status()
    except requests.RequestException as exc:
        raise RuntimeError(
            f"Не вдалося отримати дані NASA POWER: {exc}"
        ) from exc

    try:
        payload: dict[str, Any] = response.json()
        parameter_data = payload["properties"]["parameter"]
    except (ValueError, KeyError) as exc:
        raise RuntimeError(
            "NASA POWER не повернув очікуваний блок даних."
        ) from exc

    frame = pd.DataFrame(parameter_data)
    frame.index = pd.to_datetime(
        frame.index,
        format="%Y%m%d%H",
        utc=True,
    )
    frame.index = frame.index.tz_convert(timezone_name)
    frame.index.name = "time_local"

    frame = frame.replace(-999, pd.NA)
    frame = frame.apply(pd.to_numeric, errors="coerce")
    frame = frame.sort_index()

    # Залишаємо невеликий запас довкола потрібного інтервалу.
    # Він потрібний для інтерполяції метеорологічних параметрів.
    buffer_start = start_local - timedelta(hours=1)
    buffer_end = end_local + timedelta(hours=1)

    frame = frame.loc[
        (frame.index >= buffer_start)
        & (frame.index <= buffer_end)
    ].copy()

    if frame.empty:
        raise RuntimeError(
            "Після приведення до місцевого часу дані відсутні."
        )

    status = (
        f"Отримано {len(frame)} погодинних записів NASA POWER. "
        f"Часовий пояс: {timezone_name}."
    )

    parameter_metadata = payload.get("parameters", {})

    return frame, status, response.url, parameter_metadata


@st.cache_data(ttl=1800, show_spinner=False)
def fetch_open_meteo_forecast(latitude: float, longitude: float, timezone_name: str) -> pd.DataFrame:
    """Погодинний прогноз Open-Meteo на 14 діб і дві минулі доби, приведений до назв та одиниць NASA POWER."""
    names = {"shortwave_radiation": "ALLSKY_SFC_SW_DWN", "direct_normal_irradiance": "ALLSKY_SFC_SW_DNI", "diffuse_radiation": "ALLSKY_SFC_SW_DIFF",
             "temperature_2m": "T2M", "relative_humidity_2m": "RH2M", "dew_point_2m": "T2MDEW", "wind_speed_10m": "WS10M", "surface_pressure": "PS"}
    try:
        response = requests.get(OPEN_METEO_URL, params={
            "latitude": round(float(latitude), 2), "longitude": round(float(longitude), 2), "hourly": ",".join(names),
            "past_days": 2, "forecast_days": 14, "timezone": "UTC", "wind_speed_unit": "ms"}, timeout=45)
        response.raise_for_status()
        frame = pd.DataFrame(response.json()["hourly"])
    except (requests.RequestException, ValueError, KeyError) as exc:
        raise RuntimeError("Не вдалося отримати прогноз Open-Meteo. Перевір інтернет і спробуй пізніше.") from exc
    return open_meteo_to_nasa(frame.rename(columns=names), timezone_name)


def open_meteo_to_nasa(frame: pd.DataFrame, timezone_name: str) -> pd.DataFrame:
    """Випромінювання Open-Meteo є середнім за попередню годину, а в NASA POWER — за наступну, тому його зсунуто на годину."""
    frame = frame.set_index(pd.to_datetime(frame["time"], utc=True)).drop(columns="time").apply(pd.to_numeric, errors="coerce")
    frame[SOLAR_COLUMNS] = frame[SOLAR_COLUMNS].shift(-1)
    frame["PS"] = frame["PS"] / 10.0  # гПа → кПа
    frame = frame.dropna()
    frame.index = frame.index.tz_convert(timezone_name)
    frame.index.name = "time_local"
    return frame


def build_10min_weather(
    nasa_hourly: pd.DataFrame,
    timeline: pd.DataFrame,
) -> pd.DataFrame:
    """
    Приводить погодинні дані NASA POWER до часової шкали моделі.

    Сонячне випромінювання:
    погодинне середнє значення поширюється на 10-хвилинні інтервали
    відповідної години (forward fill). Це зберігає погодинне середнє
    та не створює штучних внутрішньогодинних піків.

    Температура, вологість, точка роси, вітер і тиск:
    використовується лінійна інтерполяція в часі.
    """
    target_index = timeline.index
    combined_index = nasa_hourly.index.union(target_index).sort_values()

    result = pd.DataFrame(index=target_index)
    result.index.name = "time_local"

    solar = (
        nasa_hourly[SOLAR_COLUMNS]
        .reindex(combined_index)
        .ffill()
        .reindex(target_index)
    )

    meteo = (
        nasa_hourly[METEO_COLUMNS]
        .reindex(combined_index)
        .interpolate(method="time")
        .ffill()
        .bfill()
        .reindex(target_index)
    )

    result = result.join(solar)
    result = result.join(meteo)
    result.insert(
        0,
        "operating_mode",
        timeline["operating_mode"],
    )
    result.insert(
        1,
        "elapsed_hours",
        timeline["elapsed_hours"],
    )

    return result



def saturation_vapor_pressure_kpa(temperature_c):
    """
    Тиск насиченої водяної пари над рідкою водою, кПа.

    Використано інженерне наближення типу Magnus для температур,
    характерних для сушіння та зовнішнього повітря.
    """
    import numpy as np

    t = pd.Series(temperature_c, dtype="float64")
    return 0.61094 * np.exp((17.625 * t) / (t + 243.04))


def calculate_psychrometric_state(
    weather_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Розраховує стан зовнішнього вологого повітря для кожного
    часового інтервалу моделі.

    Вихідні величини:
    - p_ws_kpa: тиск насиченої водяної пари, кПа;
    - p_v_kpa: парціальний тиск водяної пари, кПа;
    - humidity_ratio_kg_kg: вологовміст, кг води/кг сухого повітря;
    - enthalpy_kj_kg_da: ентальпія, кДж/кг сухого повітря;
    - dew_point_calc_c: розрахункова температура точки роси, °C;
    - dew_point_error_c: різниця між розрахунковою точкою роси
      та T2MDEW NASA POWER, °C;
    - moist_air_density_kg_m3: густина вологого повітря, кг/м³;
    - specific_volume_m3_kg_da: питомий об'єм, м³/кг сухого повітря.
    """
    import numpy as np

    required = {"T2M", "RH2M", "PS"}
    missing = required - set(weather_df.columns)
    if missing:
        raise ValueError(
            "Для психрометричного розрахунку відсутні стовпці: "
            + ", ".join(sorted(missing))
        )

    result = weather_df.copy()

    t_c = pd.to_numeric(result["T2M"], errors="coerce")
    rh_pct = pd.to_numeric(result["RH2M"], errors="coerce")
    p_kpa = pd.to_numeric(result["PS"], errors="coerce")

    if t_c.isna().any() or rh_pct.isna().any() or p_kpa.isna().any():
        raise ValueError(
            "У часовому ряді є пропущені T2M, RH2M або PS. "
            "Спочатку перевірте погодні дані."
        )

    if ((rh_pct < 0) | (rh_pct > 100)).any():
        raise ValueError(
            "Відносна вологість повинна бути в межах 0–100 %."
        )

    p_ws = saturation_vapor_pressure_kpa(t_c)
    p_v = (rh_pct / 100.0) * p_ws

    if (p_v >= p_kpa).any():
        raise ValueError(
            "Парціальний тиск водяної пари дорівнює або перевищує "
            "атмосферний тиск. Перевірте вихідні дані."
        )

    # Вологовміст, кг води / кг сухого повітря
    humidity_ratio = 0.621945 * p_v / (p_kpa - p_v)

    # Ентальпія вологого повітря, кДж / кг сухого повітря
    enthalpy = (
        1.006 * t_c
        + humidity_ratio * (2501.0 + 1.86 * t_c)
    )

    # Розрахункова температура точки роси через обернену формулу Magnus
    # Використовуємо RH не нижче 1e-6, щоб уникнути log(0).
    rh_fraction = (rh_pct / 100.0).clip(lower=1e-6)
    gamma = np.log(rh_fraction) + (17.625 * t_c) / (243.04 + t_c)
    dew_point_calc = 243.04 * gamma / (17.625 - gamma)

    # Густина вологого повітря через суму парціальних густин.
    # p у Па; температури в К.
    t_k = t_c + 273.15
    p_v_pa = p_v * 1000.0
    p_da_pa = (p_kpa - p_v) * 1000.0

    r_da = 287.055
    r_v = 461.495

    moist_air_density = (
        p_da_pa / (r_da * t_k)
        + p_v_pa / (r_v * t_k)
    )

    # Питомий об'єм на 1 кг сухого повітря
    specific_volume = (
        r_da * t_k * (1.0 + 1.607858 * humidity_ratio)
        / (p_kpa * 1000.0)
    )

    result["p_ws_kpa"] = p_ws
    result["p_v_kpa"] = p_v
    result["humidity_ratio_kg_kg"] = humidity_ratio
    result["humidity_ratio_g_kg"] = humidity_ratio * 1000.0
    result["enthalpy_kj_kg_da"] = enthalpy
    result["dew_point_calc_c"] = dew_point_calc
    result["moist_air_density_kg_m3"] = moist_air_density
    result["specific_volume_m3_kg_da"] = specific_volume

    if "T2MDEW" in result.columns:
        nasa_dew = pd.to_numeric(
            result["T2MDEW"],
            errors="coerce",
        )
        result["dew_point_error_c"] = (
            result["dew_point_calc_c"] - nasa_dew
        )
        result["dew_point_abs_error_c"] = (
            result["dew_point_error_c"].abs()
        )

    return result


def summarize_psychrometrics(
    psychro_df: pd.DataFrame,
) -> pd.DataFrame:
    """Формує коротку таблицю основних психрометричних показників."""
    rows = [
        (
            "Середній вологовміст",
            psychro_df["humidity_ratio_g_kg"].mean(),
            "г води/кг сухого повітря",
        ),
        (
            "Мінімальний вологовміст",
            psychro_df["humidity_ratio_g_kg"].min(),
            "г води/кг сухого повітря",
        ),
        (
            "Максимальний вологовміст",
            psychro_df["humidity_ratio_g_kg"].max(),
            "г води/кг сухого повітря",
        ),
        (
            "Середня ентальпія",
            psychro_df["enthalpy_kj_kg_da"].mean(),
            "кДж/кг сухого повітря",
        ),
        (
            "Мінімальна розрахункова точка роси",
            psychro_df["dew_point_calc_c"].min(),
            "°C",
        ),
        (
            "Максимальна розрахункова точка роси",
            psychro_df["dew_point_calc_c"].max(),
            "°C",
        ),
        (
            "Середня густина вологого повітря",
            psychro_df["moist_air_density_kg_m3"].mean(),
            "кг/м³",
        ),
    ]

    if "dew_point_abs_error_c" in psychro_df.columns:
        rows.append(
            (
                "Середнє абсолютне відхилення точки роси від NASA",
                psychro_df["dew_point_abs_error_c"].mean(),
                "°C",
            )
        )
        rows.append(
            (
                "Максимальне абсолютне відхилення точки роси від NASA",
                psychro_df["dew_point_abs_error_c"].max(),
                "°C",
            )
        )

    return pd.DataFrame(
        rows,
        columns=["Показник", "Значення", "Одиниця"],
    )


def calculate_required_moisture_removal_profile(
    timeline: pd.DataFrame,
    water_to_remove_kg: float,
    dry_matter_kg: float,
    initial_water_kg: float,
    step_minutes: int,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Пункт 10. Цільова середня швидкість видалення води.

    У денному режимі приймається постійна середня цільова швидкість,
    у нічному режимі — нульова. Це не фактична кінетика сушіння.
    """
    if water_to_remove_kg <= 0:
        raise ValueError("Маса води до видалення повинна бути > 0.")
    if dry_matter_kg <= 0:
        raise ValueError("Маса сухої речовини повинна бути > 0.")

    result = timeline.copy()
    active_mask = result["operating_mode"] == "Денний режим"
    active_intervals = int(active_mask.sum())

    if active_intervals == 0:
        raise ValueError("У циклі немає денних інтервалів сушіння.")

    active_hours = active_intervals * step_minutes / 60.0
    avg_rate_kg_h = water_to_remove_kg / active_hours
    water_per_interval_kg = avg_rate_kg_h * step_minutes / 60.0

    result["required_moisture_removal_rate_kg_h"] = 0.0
    result.loc[
        active_mask, "required_moisture_removal_rate_kg_h"
    ] = avg_rate_kg_h

    result["target_water_removed_interval_kg"] = 0.0
    result.loc[
        active_mask, "target_water_removed_interval_kg"
    ] = water_per_interval_kg

    result["target_cumulative_water_removed_kg"] = (
        result["target_water_removed_interval_kg"]
        .cumsum()
        .clip(upper=water_to_remove_kg)
    )

    final_water_kg = initial_water_kg - water_to_remove_kg

    result["target_water_remaining_kg"] = (
        initial_water_kg
        - result["target_cumulative_water_removed_kg"]
    ).clip(lower=final_water_kg)

    result["target_product_mass_kg"] = (
        dry_matter_kg + result["target_water_remaining_kg"]
    )

    result["target_product_moisture_wb_pct"] = (
        result["target_water_remaining_kg"]
        / result["target_product_mass_kg"]
        * 100.0
    )

    result["target_product_moisture_db_kg_kg"] = (
        result["target_water_remaining_kg"] / dry_matter_kg
    )

    summary = {
        "active_intervals": active_intervals,
        "active_hours": active_hours,
        "average_required_rate_kg_h": avg_rate_kg_h,
        "average_required_rate_g_h": avg_rate_kg_h * 1000.0,
        "average_required_rate_g_min": avg_rate_kg_h * 1000.0 / 60.0,
        "water_per_active_interval_kg": water_per_interval_kg,
        "water_per_active_interval_g": water_per_interval_kg * 1000.0,
    }

    return result, summary


def summarize_required_moisture_removal(
    water_to_remove_kg: float,
    step_minutes: int,
    summary: dict[str, float],
) -> pd.DataFrame:
    return pd.DataFrame(
        {
            "Показник": [
                "Маса води, яку необхідно видалити",
                "Сумарна тривалість активного сушіння",
                "Середня потрібна швидкість видалення води",
                "Середня потрібна швидкість видалення води",
                "Середня потрібна швидкість видалення води",
                f"Вода за один активний інтервал ({step_minutes} хв)",
            ],
            "Значення": [
                water_to_remove_kg,
                summary["active_hours"],
                summary["average_required_rate_kg_h"],
                summary["average_required_rate_g_h"],
                summary["average_required_rate_g_min"],
                summary["water_per_active_interval_g"],
            ],
            "Одиниця": [
                "кг",
                "год",
                "кг/год",
                "г/год",
                "г/хв",
                "г/інтервал",
            ],
        }
    )


def calculate_dryer_geometry(
    product_mass_kg: float,
    chamber_length_m: float,
    chamber_width_m: float,
    chamber_height_m: float,
    tray_count: int,
    tray_length_m: float,
    tray_width_m: float,
    layer_thickness_m: float,
    tray_pitch_m: float,
    airflow_direction: str,
    reference_bulk_density_kg_m3: float | None = None,
) -> dict[str, float | str | None]:
    """
    Пункт 11. Геометричні параметри сушильної камери та шару продукту.

    Розрахунок не задає витрату повітря і не використовує припущення
    щодо стану повітря на виході. Формуються лише геометричні та
    масо-геометричні характеристики, потрібні для наступних етапів.
    """
    positive_values = {
        "Початкова маса продукту": product_mass_kg,
        "Довжина камери": chamber_length_m,
        "Ширина камери": chamber_width_m,
        "Висота камери": chamber_height_m,
        "Довжина лотка": tray_length_m,
        "Ширина лотка": tray_width_m,
        "Товщина шару": layer_thickness_m,
        "Крок між ярусами": tray_pitch_m,
    }

    for name, value in positive_values.items():
        if value <= 0:
            raise ValueError(f"{name} має бути більше нуля.")

    if tray_count < 1:
        raise ValueError("Кількість лотків має бути не меншою за 1.")

    chamber_volume_m3 = (
        chamber_length_m
        * chamber_width_m
        * chamber_height_m
    )

    tray_area_m2 = tray_length_m * tray_width_m
    total_drying_area_m2 = tray_count * tray_area_m2

    product_layer_volume_m3 = (
        total_drying_area_m2
        * layer_thickness_m
    )

    specific_loading_kg_m2 = (
        product_mass_kg / total_drying_area_m2
    )

    calculated_bulk_loading_kg_m3 = (
        product_mass_kg / product_layer_volume_m3
    )

    chamber_fill_fraction_pct = (
        product_layer_volume_m3
        / chamber_volume_m3
        * 100.0
    )

    if airflow_direction == "Уздовж довжини камери":
        gross_flow_area_m2 = (
            chamber_width_m * chamber_height_m
        )
        flow_path_length_m = chamber_length_m

    elif airflow_direction == "Уздовж ширини камери":
        gross_flow_area_m2 = (
            chamber_length_m * chamber_height_m
        )
        flow_path_length_m = chamber_width_m

    elif airflow_direction == "Вертикально":
        gross_flow_area_m2 = (
            chamber_length_m * chamber_width_m
        )
        flow_path_length_m = chamber_height_m

    else:
        raise ValueError("Невідомий напрям основного потоку повітря.")

    # Геометрична перевірка розміщення лотка у плані.
    tray_fits_in_plan = (
        tray_length_m <= chamber_length_m
        and tray_width_m <= chamber_width_m
    )

    # Спрощена перевірка вертикального розміщення ярусів.
    # Товщина самих лотків і крайові зазори тут ще не враховуються.
    required_stack_height_m = (
        (tray_count - 1) * tray_pitch_m
        + layer_thickness_m
    )
    stack_fits_height = (
        required_stack_height_m <= chamber_height_m
    )

    required_layer_thickness_from_reference_m = None
    bulk_density_difference_pct = None

    if (
        reference_bulk_density_kg_m3 is not None
        and reference_bulk_density_kg_m3 > 0
    ):
        required_layer_thickness_from_reference_m = (
            product_mass_kg
            / (
                reference_bulk_density_kg_m3
                * total_drying_area_m2
            )
        )

        bulk_density_difference_pct = (
            (
                calculated_bulk_loading_kg_m3
                - reference_bulk_density_kg_m3
            )
            / reference_bulk_density_kg_m3
            * 100.0
        )

    return {
        "chamber_volume_m3": chamber_volume_m3,
        "tray_area_m2": tray_area_m2,
        "total_drying_area_m2": total_drying_area_m2,
        "product_layer_volume_m3": product_layer_volume_m3,
        "specific_loading_kg_m2": specific_loading_kg_m2,
        "calculated_bulk_loading_kg_m3": (
            calculated_bulk_loading_kg_m3
        ),
        "chamber_fill_fraction_pct": chamber_fill_fraction_pct,
        "gross_flow_area_m2": gross_flow_area_m2,
        "flow_path_length_m": flow_path_length_m,
        "required_stack_height_m": required_stack_height_m,
        "tray_fits_in_plan": tray_fits_in_plan,
        "stack_fits_height": stack_fits_height,
        "reference_bulk_density_kg_m3": (
            reference_bulk_density_kg_m3
        ),
        "required_layer_thickness_from_reference_m": (
            required_layer_thickness_from_reference_m
        ),
        "bulk_density_difference_pct": (
            bulk_density_difference_pct
        ),
        # Початкові геометричні параметри зберігаються окремо,
        # щоб наступні етапи могли коректно пов'язувати локальну
        # швидкість повітря в шарі з реальною витратою вентилятора.
        "tray_count": int(tray_count),
        "tray_length_m": float(tray_length_m),
        "tray_width_m": float(tray_width_m),
        "layer_thickness_m": float(layer_thickness_m),
        "tray_pitch_m": float(tray_pitch_m),
        "airflow_direction": airflow_direction,
        "chamber_length_m": float(chamber_length_m),
        "chamber_width_m": float(chamber_width_m),
        "chamber_height_m": float(chamber_height_m),
    }


def relative_humidity_from_humidity_ratio(
    temperature_c,
    humidity_ratio_kg_kg,
    pressure_kpa,
):
    """
    Визначає відносну вологість повітря за температурою,
    вологовмістом і повним тиском.

    humidity_ratio_kg_kg: кг води / кг сухого повітря
    pressure_kpa: кПа
    """
    import numpy as np

    t = pd.Series(temperature_c, dtype="float64")
    w = pd.Series(humidity_ratio_kg_kg, dtype="float64")
    p = pd.Series(pressure_kpa, dtype="float64")

    p_v = w * p / (0.621945 + w)
    p_ws = saturation_vapor_pressure_kpa(t)

    rh = 100.0 * p_v / p_ws
    return rh.clip(lower=0.0, upper=100.0)


def modified_oswin_wheat_pionier(
    temperature_c,
    relative_humidity_pct,
) -> pd.DataFrame:
    """
    Рівноважний вологовміст пшениці Triticum aestivum L.,
    cv. 'Pionier' за Modified Oswin model, Ramaj et al. (2021).

    X_eq = (C1 + C2*T) *
           [(RH/100)/(1 - RH/100)]^(1/C3)

    Коефіцієнти:
        C1 = 0.129
        C2 = -6.460e-4 1/°C
        C3 = 2.944

    Діапазон експериментальної валідації:
        10 <= T <= 50 °C
        5.7 <= RH <= 86.8 %

    X_eq: кг води / кг сухої речовини (dry basis).
    """
    import numpy as np

    c1 = 0.129
    c2 = -6.460e-4
    c3 = 2.944

    t = pd.Series(temperature_c, dtype="float64")
    rh = pd.Series(relative_humidity_pct, dtype="float64")

    valid = (
        t.between(10.0, 50.0, inclusive="both")
        & rh.between(5.7, 86.8, inclusive="both")
    )

    aw = rh / 100.0

    x_eq = pd.Series(np.nan, index=t.index, dtype="float64")

    safe = valid & (aw > 0.0) & (aw < 1.0)

    x_eq.loc[safe] = (
        (c1 + c2 * t.loc[safe])
        * (
            aw.loc[safe]
            / (1.0 - aw.loc[safe])
        ) ** (1.0 / c3)
    )

    w_eq_wb_pct = (
        x_eq / (1.0 + x_eq) * 100.0
    )

    return pd.DataFrame(
        {
            "equilibrium_moisture_db_kg_kg": x_eq,
            "equilibrium_moisture_wb_pct": w_eq_wb_pct,
            "oswin_validity_ok": valid,
        },
        index=t.index,
    )


def equilibrium_moisture_series(temperature_c, relative_humidity_pct) -> pd.DataFrame:
    """Рівноважний вологовміст вибраного продукту за Modified Oswin."""
    if MAT['key'] == 'wheat':
        return modified_oswin_wheat_pionier(temperature_c=temperature_c, relative_humidity_pct=relative_humidity_pct)
    t = pd.Series(temperature_c, dtype='float64')
    rh = pd.Series(relative_humidity_pct, dtype='float64')
    x = pd.Series([equilibrium_moisture_oswin_scalar(a, b)[0] for a, b in zip(t, rh)], index=t.index, dtype='float64')
    return pd.DataFrame({'equilibrium_moisture_db_kg_kg': x, 'equilibrium_moisture_wb_pct': 100 * x / (1 + x), 'oswin_validity_ok': x.notna()}, index=t.index)


def drying_rate_series(temperature_c, relative_humidity_pct, air_velocity_m_s: float) -> pd.DataFrame:
    """Параметри кінетики вибраного продукту; для яблук k = τ⁻ⁿ."""
    if MAT['key'] == 'wheat':
        return page_k_wheat_pionier(temperature_c=temperature_c, relative_humidity_pct=relative_humidity_pct, air_velocity_m_s=air_velocity_m_s)
    t = pd.Series(temperature_c, dtype='float64')
    rh = pd.Series(relative_humidity_pct, dtype='float64')
    rows = []
    for a, b in zip(t, rh):
        k, status = page_k_scalar_wheat_pionier(a, b, air_velocity_m_s)
        ok = status in ('validated', 'rh_extrapolation')
        tau, n = apple_tau_n(a, b, air_velocity_m_s) if ok else (float('nan'), float('nan'))
        clip = min(b, MAT['rh'][1]) if ok else float('nan')
        kc = 1.0 / apple_tau_n(a, clip, air_velocity_m_s)[0] ** n if ok else float('nan')
        rows.append((k, n, 'extrapolated_rh' if status == 'rh_extrapolation' else status, status == 'validated', status == 'rh_extrapolation',
                     clip, kc, (k - kc) / kc * 100 if ok else float('nan')))
    out = pd.DataFrame(rows, index=t.index, columns=['page_k_min_inv', 'page_n', 'page_status', 'page_validity_ok', 'page_extrapolated_rh',
                       'page_rh_clipped_for_check_pct', 'page_k_rh_clipped_check_min_inv', 'page_k_extrapolation_difference_pct'])
    return out


def calculate_equilibrium_moisture_profile(
    psychro_df: pd.DataFrame,
    drying_temperature_c: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Етап 13.

    Для активного денного режиму:
    1. Береться вологовміст зовнішнього повітря з етапу 9.
    2. Повітря умовно нагрівається до заданої температури сушіння
       без додавання/видалення вологи, тому d = const.
    3. За d, p і T_суш визначається RH сушильного агента на вході.
    4. За Modified Oswin визначається X_eq пшениці.

    У нічному режимі X_eq тут не розраховується, оскільки нічний
    температурний режим ще не сформований як режим активного сушіння.
    """
    import numpy as np

    required = {
        "humidity_ratio_kg_kg",
        "PS",
        "operating_mode",
    }
    missing = required - set(psychro_df.columns)

    if missing:
        raise ValueError(
            "Для етапу 13 відсутні параметри з етапу 9: "
            + ", ".join(sorted(missing))
        )

    result = psychro_df.copy()

    day_mask = result["operating_mode"] == "Денний режим"

    result["drying_air_temperature_c"] = np.nan
    result.loc[
        day_mask,
        "drying_air_temperature_c",
    ] = float(drying_temperature_c)

    rh_drying = pd.Series(
        np.nan,
        index=result.index,
        dtype="float64",
    )

    if day_mask.any():
        rh_calc = relative_humidity_from_humidity_ratio(
            temperature_c=pd.Series(
                float(drying_temperature_c),
                index=result.index[day_mask],
            ),
            humidity_ratio_kg_kg=result.loc[
                day_mask,
                "humidity_ratio_kg_kg",
            ],
            pressure_kpa=result.loc[
                day_mask,
                "PS",
            ],
        )
        rh_calc.index = result.index[day_mask]
        rh_drying.loc[day_mask] = rh_calc

    result["drying_air_inlet_rh_pct"] = rh_drying

    oswin = equilibrium_moisture_series(
        temperature_c=result["drying_air_temperature_c"],
        relative_humidity_pct=result["drying_air_inlet_rh_pct"],
    )

    result["equilibrium_moisture_db_kg_kg"] = (
        oswin["equilibrium_moisture_db_kg_kg"]
    )
    result["equilibrium_moisture_wb_pct"] = (
        oswin["equilibrium_moisture_wb_pct"]
    )
    result["oswin_validity_ok"] = (
        oswin["oswin_validity_ok"]
    )

    active = result.loc[day_mask].copy()
    valid_active = active.loc[
        active["oswin_validity_ok"]
    ].copy()

    invalid_active_count = int(
        (~active["oswin_validity_ok"]).sum()
    )

    if valid_active.empty:
        summary = {
            "mean_drying_air_rh_pct": float("nan"),
            "min_drying_air_rh_pct": float("nan"),
            "max_drying_air_rh_pct": float("nan"),
            "mean_xeq_db_kg_kg": float("nan"),
            "min_xeq_db_kg_kg": float("nan"),
            "max_xeq_db_kg_kg": float("nan"),
            "mean_weq_wb_pct": float("nan"),
            "invalid_active_intervals": invalid_active_count,
        }
    else:
        summary = {
            "mean_drying_air_rh_pct": float(
                valid_active["drying_air_inlet_rh_pct"].mean()
            ),
            "min_drying_air_rh_pct": float(
                valid_active["drying_air_inlet_rh_pct"].min()
            ),
            "max_drying_air_rh_pct": float(
                valid_active["drying_air_inlet_rh_pct"].max()
            ),
            "mean_xeq_db_kg_kg": float(
                valid_active[
                    "equilibrium_moisture_db_kg_kg"
                ].mean()
            ),
            "min_xeq_db_kg_kg": float(
                valid_active[
                    "equilibrium_moisture_db_kg_kg"
                ].min()
            ),
            "max_xeq_db_kg_kg": float(
                valid_active[
                    "equilibrium_moisture_db_kg_kg"
                ].max()
            ),
            "mean_weq_wb_pct": float(
                valid_active[
                    "equilibrium_moisture_wb_pct"
                ].mean()
            ),
            "invalid_active_intervals": invalid_active_count,
        }

    return result, summary


def page_k_wheat_pionier(
    temperature_c,
    relative_humidity_pct,
    air_velocity_m_s: float,
):
    """
    Generalized Page k parameter for wheat cv. 'Pionier'
    according to Ramaj et al. (2021):

        k = 2.8e-3 * exp(0.059*T) * RH^(-0.139) * v^(0.025)

    T  : °C
    RH : %
    v  : m/s

    Experimental Page domain reported by the source:
        T = 10...50 °C
        RH = 20...60 %
        v = 0.15...1.00 m/s

    Policy used here:
    - k is "validated" when all three variables are within the
      experimental Page domain;
    - if T and v are within the source range but RH is outside
      20...60 %, the same correlation is evaluated and explicitly
      marked as "extrapolated_rh";
    - if T or v are outside the source range, k is not calculated.

    This preserves the real calculated RH instead of artificially
    clipping it to 20 or 60 %.
    """
    import numpy as np

    t = pd.Series(temperature_c, dtype="float64")
    rh = pd.Series(relative_humidity_pct, dtype="float64")

    tv_valid = (
        t.between(10.0, 50.0, inclusive="both")
        & (0.15 <= float(air_velocity_m_s) <= 1.00)
    )

    rh_physical = (
        (rh > 0.0)
        & (rh < 100.0)
    )

    validated = (
        tv_valid
        & rh.between(20.0, 60.0, inclusive="both")
    )

    extrapolated_rh = (
        tv_valid
        & rh_physical
        & ~rh.between(20.0, 60.0, inclusive="both")
    )

    calculable = validated | extrapolated_rh

    k = pd.Series(
        np.nan,
        index=t.index,
        dtype="float64",
    )

    k.loc[calculable] = (
        2.8e-3
        * np.exp(0.059 * t.loc[calculable])
        * rh.loc[calculable] ** (-0.139)
        * float(air_velocity_m_s) ** 0.025
    )

    # Diagnostic comparison only:
    # what k would be if RH were limited to the nearest validated
    # Page boundary (20 or 60 %). This is NOT used as the model input.
    rh_clipped = rh.clip(lower=20.0, upper=60.0)

    k_rh_clipped = pd.Series(
        np.nan,
        index=t.index,
        dtype="float64",
    )

    clipped_calculable = tv_valid & rh_physical

    k_rh_clipped.loc[clipped_calculable] = (
        2.8e-3
        * np.exp(0.059 * t.loc[clipped_calculable])
        * rh_clipped.loc[clipped_calculable] ** (-0.139)
        * float(air_velocity_m_s) ** 0.025
    )

    k_difference_pct = (
        (k - k_rh_clipped)
        / k_rh_clipped
        * 100.0
    )

    status = pd.Series(
        "outside_model_domain",
        index=t.index,
        dtype="object",
    )
    status.loc[validated] = "validated"
    status.loc[extrapolated_rh] = "extrapolated_rh"

    return pd.DataFrame(
        {
            "page_k_min_inv": k,
            "page_n": 0.784,
            "page_status": status,
            "page_validity_ok": validated,
            "page_extrapolated_rh": extrapolated_rh,
            "page_rh_clipped_for_check_pct": rh_clipped,
            "page_k_rh_clipped_check_min_inv": k_rh_clipped,
            "page_k_extrapolation_difference_pct": k_difference_pct,
        },
        index=t.index,
    )

def prepare_heat_mass_transfer_inputs(
    equilibrium_profile: pd.DataFrame,
    air_velocity_m_s: float,
) -> tuple[pd.DataFrame, dict[str, float]]:
    """
    Stage 14: prepares time-dependent quantities for the coupled
    heat-and-mass-transfer system.

    Page:
    - validated: RH=20...60 %, T=10...50 °C, v=0.15...1.00 m/s;
    - extrapolated_rh: T and v are inside the source range, but RH
      is outside 20...60 %. k is calculated and clearly flagged;
    - outside_model_domain: T or v is outside the source range,
      or RH is nonphysical.

    Modified Oswin validity remains an independent check.
    """
    required = {
        "operating_mode",
        "drying_air_temperature_c",
        "drying_air_inlet_rh_pct",
        "equilibrium_moisture_db_kg_kg",
        "oswin_validity_ok",
    }

    missing = required - set(equilibrium_profile.columns)
    if missing:
        raise ValueError(
            "Для етапу 14 відсутні результати попередніх етапів: "
            + ", ".join(sorted(missing))
        )

    result = equilibrium_profile.copy()

    page = drying_rate_series(
        temperature_c=result["drying_air_temperature_c"],
        relative_humidity_pct=result["drying_air_inlet_rh_pct"],
        air_velocity_m_s=air_velocity_m_s,
    )

    for col in page.columns:
        result[col] = page[col]

    result["air_velocity_m_s"] = float(air_velocity_m_s)

    # Combined status for later use of Page + Modified Oswin.
    result["drying_model_status"] = "outside_model_domain"

    oswin_ok = result["oswin_validity_ok"].fillna(False)
    page_valid = result["page_status"] == "validated"
    page_extrap = result["page_status"] == "extrapolated_rh"

    result.loc[
        oswin_ok & page_valid,
        "drying_model_status",
    ] = "validated"

    result.loc[
        oswin_ok & page_extrap,
        "drying_model_status",
    ] = "page_rh_extrapolation"

    result.loc[
        ~oswin_ok,
        "drying_model_status",
    ] = "outside_oswin_domain"

    day_mask = result["operating_mode"] == "Денний режим"
    active = result.loc[day_mask]

    validated_active = active.loc[
        active["drying_model_status"] == "validated"
    ]

    extrapolated_active = active.loc[
        active["drying_model_status"] == "page_rh_extrapolation"
    ]

    usable_active = active.loc[
        active["drying_model_status"].isin(
            ["validated", "page_rh_extrapolation"]
        )
    ]

    unusable_active = active.loc[
        ~active["drying_model_status"].isin(
            ["validated", "page_rh_extrapolation"]
        )
    ]

    extrap_diff = pd.to_numeric(
        extrapolated_active[
            "page_k_extrapolation_difference_pct"
        ],
        errors="coerce",
    ).abs()

    summary = {
        "air_velocity_m_s": float(air_velocity_m_s),
        "active_intervals": int(day_mask.sum()),
        "validated_active_intervals": int(
            validated_active.shape[0]
        ),
        "extrapolated_active_intervals": int(
            extrapolated_active.shape[0]
        ),
        "usable_active_intervals": int(
            usable_active.shape[0]
        ),
        "unusable_active_intervals": int(
            unusable_active.shape[0]
        ),
        "mean_k_min_inv": (
            float(usable_active["page_k_min_inv"].mean())
            if not usable_active.empty
            else float("nan")
        ),
        "min_k_min_inv": (
            float(usable_active["page_k_min_inv"].min())
            if not usable_active.empty
            else float("nan")
        ),
        "max_k_min_inv": (
            float(usable_active["page_k_min_inv"].max())
            if not usable_active.empty
            else float("nan")
        ),
        "mean_abs_k_extrapolation_difference_pct": (
            float(extrap_diff.mean())
            if not extrap_diff.empty
            else 0.0
        ),
        "max_abs_k_extrapolation_difference_pct": (
            float(extrap_diff.max())
            if not extrap_diff.empty
            else 0.0
        ),
    }

    return result, summary


def calculate_dry_air_density_kg_m3(
    temperature_c,
    humidity_ratio_kg_kg,
    pressure_kpa,
):
    """
    Густина саме сухої складової вологого повітря, кг сухого
    повітря/м³ вологого повітря.
    """
    t_k = pd.Series(temperature_c, dtype="float64") + 273.15
    w = pd.Series(humidity_ratio_kg_kg, dtype="float64")
    p = pd.Series(pressure_kpa, dtype="float64")

    p_v = w * p / (0.621945 + w)
    p_da_pa = (p - p_v) * 1000.0

    return p_da_pa / (287.055 * t_k)


def moist_air_enthalpy_kj_kg_da(
    temperature_c,
    humidity_ratio_kg_kg,
):
    """
    Ентальпія вологого повітря, кДж/кг сухого повітря.
    """
    t = pd.Series(temperature_c, dtype="float64")
    w = pd.Series(humidity_ratio_kg_kg, dtype="float64")

    return 1.006 * t + w * (2501.0 + 1.86 * t)


def temperature_from_enthalpy_and_humidity_ratio(
    enthalpy_kj_kg_da,
    humidity_ratio_kg_kg,
):
    """
    Температура вологого повітря з рівняння ентальпії:
        h = 1.006*T + d*(2501 + 1.86*T)

    Використовується лише для діагностичної адіабатичної оцінки
    стану повітря на виході.
    """
    h = pd.Series(enthalpy_kj_kg_da, dtype="float64")
    w = pd.Series(humidity_ratio_kg_kg, dtype="float64")

    return (h - 2501.0 * w) / (1.006 + 1.86 * w)


def saturation_humidity_ratio_kg_kg(
    temperature_c: float,
    pressure_kpa: float,
) -> float:
    """
    Saturation humidity ratio, kg water / kg dry air.
    """
    p_ws = moist_psat(float(temperature_c)) if MAT['key'] == 'apple' else float(
        saturation_vapor_pressure_kpa(
            pd.Series([temperature_c], dtype="float64")
        ).iloc[0]
    )

    if p_ws >= pressure_kpa:
        return float("nan")

    return 0.621945 * p_ws / (pressure_kpa - p_ws)


def moist_air_enthalpy_scalar_kj_kg_da(
    temperature_c: float,
    humidity_ratio_kg_kg: float,
) -> float:
    return (
        1.006 * temperature_c
        + humidity_ratio_kg_kg
        * (2501.0 + 1.86 * temperature_c)
    )


def temperature_from_h_w_scalar(
    enthalpy_kj_kg_da: float,
    humidity_ratio_kg_kg: float,
) -> float:
    return (
        enthalpy_kj_kg_da
        - 2501.0 * humidity_ratio_kg_kg
    ) / (
        1.006
        + 1.86 * humidity_ratio_kg_kg
    )


def relative_humidity_scalar_pct(
    temperature_c: float,
    humidity_ratio_kg_kg: float,
    pressure_kpa: float,
) -> float:
    p_v = (
        humidity_ratio_kg_kg
        * pressure_kpa
        / (0.621945 + humidity_ratio_kg_kg)
    )

    p_ws = moist_psat(float(temperature_c)) if MAT['key'] == 'apple' else float(
        saturation_vapor_pressure_kpa(
            pd.Series([temperature_c], dtype="float64")
        ).iloc[0]
    )

    if p_ws <= 0:
        return float("nan")

    return 100.0 * p_v / p_ws


def equilibrium_moisture_oswin_scalar(
    temperature_c: float,
    relative_humidity_pct: float,
) -> tuple[float, bool]:
    """
    Modified Oswin from Ramaj et al. (2021).

    Returns:
        Xeq, validity
    """
    if MAT['key'] == 'apple':
        if not (0.0 <= temperature_c <= 80.0 and 0.0 < relative_humidity_pct <= 100.0):
            return float("nan"), False
        c1, c2, c3 = MAT['osw']
        aw = min(0.95, max(0.01, relative_humidity_pct / 100.0))
        return float((c1 + c2 * temperature_c) * (aw / (1.0 - aw)) ** (1.0 / c3)), True

    if not (
        10.0 <= temperature_c <= 50.0
        and 5.7 <= relative_humidity_pct <= 86.8
    ):
        return float("nan"), False

    aw = relative_humidity_pct / 100.0

    if not (0.0 < aw < 1.0):
        return float("nan"), False

    c1 = 0.129
    c2 = -6.460e-4
    c3 = 2.944

    xeq = (
        (c1 + c2 * temperature_c)
        * (aw / (1.0 - aw)) ** (1.0 / c3)
    )

    return float(xeq), True


def page_k_scalar_wheat_pionier(
    temperature_c: float,
    relative_humidity_pct: float,
    air_velocity_m_s: float,
) -> tuple[float, str]:
    """
    Generalized Page correlation from Ramaj et al. (2021).

    Experimental Page conditions:
        T = 10...50 °C
        RH = 20...60 %
        v = 0.15...1.00 m/s

    RH outside 20...60 % is explicitly treated as extrapolation.
    T or v outside their experimental range => no calculation.
    """
    import math

    if MAT['key'] == 'apple':
        if not (0.0 <= temperature_c <= 80.0 and 0.15 <= air_velocity_m_s <= 2.0 and 0.0 < relative_humidity_pct <= 100.0):
            return float("nan"), "outside_page_domain"
        tau, n = apple_tau_n(temperature_c, relative_humidity_pct, air_velocity_m_s)
        inside = apple_in_domain(temperature_c, relative_humidity_pct, air_velocity_m_s)
        return float(tau ** (-n)), "validated" if inside else "rh_extrapolation"

    if not (
        10.0 <= temperature_c <= 50.0
        and 0.15 <= air_velocity_m_s <= 1.00
        and 0.0 < relative_humidity_pct < 100.0
    ):
        return float("nan"), "outside_page_domain"

    k = (
        2.8e-3
        * math.exp(0.059 * temperature_c)
        * relative_humidity_pct ** (-0.139)
        * air_velocity_m_s ** 0.025
    )

    if 20.0 <= relative_humidity_pct <= 60.0:
        status = "validated"
    else:
        status = "rh_extrapolation"

    return float(k), status


def adiabatic_saturation_state(
    inlet_enthalpy_kj_kg_da: float,
    pressure_kpa: float,
    upper_temperature_c: float,
) -> tuple[float, float]:
    """
    Finds the saturated state on the same moist-air enthalpy line.

    It is used only as a physical upper bound on how much additional
    water can remain in the vapour phase during the present simplified
    stage-15 calculation.

    Returns:
        T_sat_ad, w_sat_ad
    """
    import math

    upper = min(float(upper_temperature_c), 60.0)
    lower = -30.0

    def residual(temp_c):
        w_sat = saturation_humidity_ratio_kg_kg(
            temp_c,
            pressure_kpa,
        )

        if not math.isfinite(w_sat):
            return float("nan")

        return (
            moist_air_enthalpy_scalar_kj_kg_da(
                temp_c,
                w_sat,
            )
            - inlet_enthalpy_kj_kg_da
        )

    f_low = residual(lower)
    f_high = residual(upper)

    if not (
        math.isfinite(f_low)
        and math.isfinite(f_high)
    ):
        return float("nan"), float("nan")

    # For normal unsaturated inlet air, the constant-enthalpy
    # saturation state should lie between lower and inlet T.
    if f_low > 0 or f_high < 0:
        return float("nan"), float("nan")

    for _ in range(70):
        mid = 0.5 * (lower + upper)
        f_mid = residual(mid)

        if not math.isfinite(f_mid):
            return float("nan"), float("nan")

        if f_mid > 0:
            upper = mid
        else:
            lower = mid

    t_sat = 0.5 * (lower + upper)
    w_sat = saturation_humidity_ratio_kg_kg(
        t_sat,
        pressure_kpa,
    )

    return float(t_sat), float(w_sat)


def simulate_zonal_coupled_drying_stage15(
    input_profile: pd.DataFrame,
    dry_matter_kg: float,
    initial_x_db: float,
    target_x_db: float,
    step_minutes: int,
    active_flow_area_per_path_m2: float,
    parallel_path_count: int,
    zone_count: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Improved stage 15 with a physically explicit linkage:

        v_Page  <->  active product-flow area  <->  fan flow

    Ramaj et al. (2021) measured drying-air velocity in a column
    upstream of a sample holder with a perforated bottom so that air
    flowed through the pore volume of the wheat kernels. Therefore,
    v used in the Page correlation is treated here as a LOCAL
    superficial velocity through the representative product-flow path,
    not as an automatic velocity through the full chamber cross-section.

    For one representative path:
        Vdot_path = v_Page * A_path

    For N identical parallel paths:
        Vdot_fan = N * Vdot_path

    The representative path contains:
        m_dry,path = m_dry,total / N

    The air is propagated serially through computational zones inside
    that representative path. Results are then scaled by N identical
    parallel paths.

    This allows:
    - one serial air path through all trays: N = 1;
    - parallel air distribution between trays: N = number of trays;
    - any other justified number of identical parallel branches.

    No arbitrary "chamber cross-section = Page area" assumption is used.
    """
    import math
    import numpy as np

    required = {
        "operating_mode",
        "drying_air_temperature_c",
        "humidity_ratio_kg_kg",
        "PS",
        "air_velocity_m_s",
    }

    missing = required - set(input_profile.columns)
    if missing:
        raise ValueError(
            "Для етапу 15 відсутні параметри: "
            + ", ".join(sorted(missing))
        )

    if dry_matter_kg <= 0:
        raise ValueError(
            "Маса сухої речовини має бути більшою за нуль."
        )

    if target_x_db >= initial_x_db:
        raise ValueError(
            "Кінцевий вологовміст має бути меншим за початковий."
        )

    if active_flow_area_per_path_m2 <= 0:
        raise ValueError(
            "Активна площа проходу через продукт має бути > 0."
        )

    if parallel_path_count < 1:
        raise ValueError(
            "Кількість паралельних повітряних трактів має бути >= 1."
        )

    if zone_count < 2:
        raise ValueError(
            "Для зональної моделі потрібно щонайменше 2 зони."
        )

    dt_min = float(step_minutes)
    dt_s = dt_min * 60.0
    dt_h = dt_min / 60.0

    result = input_profile.copy()
    n_rows = len(result)

    n_parallel = int(parallel_path_count)
    area_path = float(active_flow_area_per_path_m2)
    area_total = area_path * n_parallel

    # Representative path carries an equal fraction of the product.
    dry_mass_path = float(dry_matter_kg) / n_parallel
    dry_mass_zone = dry_mass_path / int(zone_count)

    # Each parallel path is assumed identical, so one path can be
    # simulated and then multiplied by N for total water removal.
    x_zone = np.full(
        int(zone_count),
        float(initial_x_db),
        dtype=float,
    )

    tau_zone_min = np.zeros(
        int(zone_count),
        dtype=float,
    )

    # Ramaj et al. (2021), розд. 2.1: зерно 0,159 кг/кг перед дослідами
    # зволожили до 0,282 ± 0,015 кг/кг d.b.; сушіння починалося з цього стану.
    source_initial_x_db = 0.282 if MAT['key'] == 'wheat' else MAT['x_max']
    source_initial_x_uncertainty = 0.015 if MAT['key'] == 'wheat' else 0.0
    source_upper_observed_x_db = (
        source_initial_x_db
        + source_initial_x_uncertainty
    )

    avg_x_start = np.full(n_rows, np.nan)
    avg_x_end = np.full(n_rows, np.nan)
    avg_wb_end = np.full(n_rows, np.nan)

    total_removed_interval = np.zeros(n_rows)
    removal_rate_kg_h = np.zeros(n_rows)

    total_air_volume_flow_m3_h = np.zeros(n_rows)
    path_air_volume_flow_m3_h = np.zeros(n_rows)

    total_dry_air_mass_flow_kg_h = np.zeros(n_rows)
    path_dry_air_mass_flow_kg_h = np.zeros(n_rows)

    inlet_w = np.full(n_rows, np.nan)
    outlet_w = np.full(n_rows, np.nan)

    inlet_t = np.full(n_rows, np.nan)
    outlet_t = np.full(n_rows, np.nan)

    inlet_rh = np.full(n_rows, np.nan)
    outlet_rh = np.full(n_rows, np.nan)

    active_drying = np.zeros(n_rows, dtype=bool)
    all_zones_target = np.zeros(n_rows, dtype=bool)

    capacity_limited_interval = np.zeros(
        n_rows,
        dtype=bool,
    )

    source_moisture_extrapolation_interval = np.zeros(
        n_rows,
        dtype=bool,
    )

    page_rh_extrapolation_interval = np.zeros(
        n_rows,
        dtype=bool,
    )

    unusable_zone_interval = np.zeros(
        n_rows,
        dtype=bool,
    )

    zone_records = []

    source_extrapolated_removed_kg = 0.0
    total_capacity_limited_kg = 0.0

    for pos in range(n_rows):
        row = result.iloc[pos]

        avg_x_start[pos] = float(x_zone.mean())

        is_day = (
            row["operating_mode"] == "Денний режим"
        )

        zones_finished_before = bool(
            np.all(
                x_zone <= float(target_x_db) + 1e-12
            )
        )

        can_run = (
            is_day
            and not zones_finished_before
            and pd.notna(row["drying_air_temperature_c"])
            and pd.notna(row["humidity_ratio_kg_kg"])
            and pd.notna(row["PS"])
            and pd.notna(row["air_velocity_m_s"])
        )

        if not can_run:
            avg_x_end[pos] = float(x_zone.mean())
            avg_wb_end[pos] = (
                avg_x_end[pos]
                / (1.0 + avg_x_end[pos])
                * 100.0
            )

            all_zones_target[pos] = bool(
                np.all(
                    x_zone
                    <= float(target_x_db) + 1e-12
                )
            )
            continue

        active_drying[pos] = True

        t_air = float(
            row["drying_air_temperature_c"]
        )
        w_air = float(
            row["humidity_ratio_kg_kg"]
        )
        p_kpa = float(row["PS"])

        # This is the LOCAL Page velocity from stage 14.
        velocity_page = float(row["air_velocity_m_s"])

        inlet_t[pos] = t_air
        inlet_w[pos] = w_air
        inlet_rh[pos] = relative_humidity_scalar_pct(
            t_air,
            w_air,
            p_kpa,
        )

        # ---------------------------------------------------------
        # Correct v_Page <-> area <-> fan flow linkage
        # ---------------------------------------------------------
        volume_flow_path_m3_s = (
            velocity_page * area_path
        )

        volume_flow_total_m3_s = (
            volume_flow_path_m3_s * n_parallel
        )

        rho_da_in = float(
            calculate_dry_air_density_kg_m3(
                temperature_c=pd.Series([t_air]),
                humidity_ratio_kg_kg=pd.Series([w_air]),
                pressure_kpa=pd.Series([p_kpa]),
            ).iloc[0]
        )

        mdot_da_path_kg_s = (
            rho_da_in * volume_flow_path_m3_s
        )

        mdot_da_total_kg_s = (
            mdot_da_path_kg_s * n_parallel
        )

        if (
            not math.isfinite(mdot_da_path_kg_s)
            or mdot_da_path_kg_s <= 0
        ):
            raise ValueError(
                "Не вдалося визначити додатну масову "
                "витрату сухого повітря в одному тракті."
            )

        path_air_volume_flow_m3_h[pos] = (
            volume_flow_path_m3_s * 3600.0
        )

        total_air_volume_flow_m3_h[pos] = (
            volume_flow_total_m3_s * 3600.0
        )

        path_dry_air_mass_flow_kg_h[pos] = (
            mdot_da_path_kg_s * 3600.0
        )

        total_dry_air_mass_flow_kg_h[pos] = (
            mdot_da_total_kg_s * 3600.0
        )

        removed_path_this_step = 0.0

        # Air propagates serially through zones of ONE representative
        # path. Parallel paths are assumed identical.
        for zone_idx in range(int(zone_count)):
            x_old = float(x_zone[zone_idx])

            zone_in_t = float(t_air)
            zone_in_w = float(w_air)

            zone_in_rh = relative_humidity_scalar_pct(
                zone_in_t,
                zone_in_w,
                p_kpa,
            )

            xeq, oswin_ok = (
                equilibrium_moisture_oswin_scalar(
                    zone_in_t,
                    zone_in_rh,
                )
            )

            k, page_status = (
                page_k_scalar_wheat_pionier(
                    zone_in_t,
                    zone_in_rh,
                    velocity_page,
                )
            )

            source_moisture_extrapolation = (
                x_old
                > source_upper_observed_x_db
                + 1e-12
            )

            if source_moisture_extrapolation:
                source_moisture_extrapolation_interval[
                    pos
                ] = True

            if page_status == "rh_extrapolation":
                page_rh_extrapolation_interval[pos] = True

            zone_finished = (
                x_old
                <= float(target_x_db) + 1e-12
            )

            model_usable = (
                not zone_finished
                and oswin_ok
                and math.isfinite(k)
                and math.isfinite(xeq)
                and x_old > xeq
            )

            page_removed_path_kg = 0.0
            air_capacity_path_kg = 0.0
            actual_removed_path_kg = 0.0
            limited_by_air_capacity = False

            if model_usable:
                n_page = 0.784

                tau_old = float(
                    tau_zone_min[zone_idx]
                )

                exponent_increment = (
                    k
                    * (
                        (tau_old + dt_min) ** n_page
                        - tau_old ** n_page
                    )
                )

                x_page = (
                    xeq
                    + (x_old - xeq)
                    * math.exp(-exponent_increment)
                )

                if MAT['key'] == 'apple':
                    x_page = apple_step(x_old, float(initial_x_db), xeq, zone_in_t, zone_in_rh, velocity_page, dt_min)
                x_page = max(
                    float(target_x_db),
                    float(x_page),
                )

                page_removed_path_kg = max(
                    0.0,
                    dry_mass_zone
                    * (x_old - x_page),
                )

                h_zone_in = (
                    moist_air_enthalpy_scalar_kj_kg_da(
                        zone_in_t,
                        zone_in_w,
                    )
                )

                _, w_sat_ad = adiabatic_saturation_state(
                    inlet_enthalpy_kj_kg_da=h_zone_in,
                    pressure_kpa=p_kpa,
                    upper_temperature_c=zone_in_t,
                )

                if math.isfinite(w_sat_ad):
                    air_capacity_path_kg = max(
                        0.0,
                        mdot_da_path_kg_s
                        * dt_s
                        * (w_sat_ad - zone_in_w),
                    )
                else:
                    air_capacity_path_kg = float("inf")

                if MAT['key'] == 'apple' and math.isfinite(w_sat_ad):
                    # Зовнішній масообмін: поверхня скибки за температури мокрого термометра (аналогія Льюїса).
                    fresh_zone_kg = dry_mass_zone * (1.0 + float(initial_x_db))
                    g_ext = apple_heat_coefficient(velocity_page, zone_in_t) / 1006.0 * apple_surface_m2(fresh_zone_kg)
                    air_capacity_path_kg = min(air_capacity_path_kg, max(0.0, g_ext * (w_sat_ad - zone_in_w) * dt_s))
                actual_removed_path_kg = min(
                    page_removed_path_kg,
                    air_capacity_path_kg,
                )

                limited_by_air_capacity = (
                    actual_removed_path_kg
                    < page_removed_path_kg - 1e-12
                )

                if limited_by_air_capacity:
                    capacity_limited_interval[pos] = True

                    # Convert the lost capacity to total dryer scale.
                    total_capacity_limited_kg += (
                        page_removed_path_kg
                        - actual_removed_path_kg
                    ) * n_parallel

                x_new = (
                    x_old
                    - actual_removed_path_kg
                    / dry_mass_zone
                )

                x_new = max(
                    float(target_x_db),
                    float(x_new),
                )

                tau_zone_min[zone_idx] += dt_min

            else:
                x_new = x_old

                if (
                    not zone_finished
                    and not model_usable
                ):
                    unusable_zone_interval[pos] = True

            x_zone[zone_idx] = x_new

            if (
                source_moisture_extrapolation
                and actual_removed_path_kg > 0
            ):
                source_extrapolated_removed_kg += (
                    actual_removed_path_kg
                    * n_parallel
                )

            removed_path_this_step += (
                actual_removed_path_kg
            )

            zone_out_w = (
                zone_in_w
                + actual_removed_path_kg
                / (
                    mdot_da_path_kg_s
                    * dt_s
                )
            )

            h_zone_in = (
                moist_air_enthalpy_scalar_kj_kg_da(
                    zone_in_t,
                    zone_in_w,
                )
            )

            zone_out_t = (
                temperature_from_h_w_scalar(
                    h_zone_in,
                    zone_out_w,
                )
            )

            zone_out_rh = (
                relative_humidity_scalar_pct(
                    zone_out_t,
                    zone_out_w,
                    p_kpa,
                )
            )

            zone_records.append(
                {
                    "time_local": (
                        result.iloc[pos]["time_local"]
                        if "time_local" in result.columns
                        else result.index[pos]
                    ),
                    "time_position": pos,
                    "zone": zone_idx + 1,
                    "zone_count": int(zone_count),
                    "parallel_path_count": n_parallel,
                    "active_flow_area_per_path_m2": area_path,
                    "total_active_flow_area_m2": area_total,
                    "page_velocity_m_s": velocity_page,
                    "fan_flow_path_m3_h": (
                        volume_flow_path_m3_s * 3600.0
                    ),
                    "fan_flow_total_m3_h": (
                        volume_flow_total_m3_s * 3600.0
                    ),
                    "x_start_db_kg_kg": x_old,
                    "x_end_db_kg_kg": x_new,
                    "moisture_end_wb_pct": (
                        x_new / (1.0 + x_new) * 100.0
                    ),
                    "air_inlet_temp_c": zone_in_t,
                    "air_inlet_rh_pct": zone_in_rh,
                    "air_inlet_humidity_ratio_g_kg": (
                        zone_in_w * 1000.0
                    ),
                    "xeq_db_kg_kg": xeq,
                    "page_k_min_inv": k,
                    "page_status": page_status,
                    "oswin_validity_ok": oswin_ok,
                    "source_initial_moisture_extrapolation": (
                        source_moisture_extrapolation
                    ),
                    "page_predicted_water_removed_path_kg": (
                        page_removed_path_kg
                    ),
                    "air_vapour_capacity_path_kg": (
                        air_capacity_path_kg
                        if math.isfinite(air_capacity_path_kg)
                        else float("nan")
                    ),
                    "actual_water_removed_path_kg": (
                        actual_removed_path_kg
                    ),
                    "actual_water_removed_total_kg": (
                        actual_removed_path_kg
                        * n_parallel
                    ),
                    "air_capacity_limited": (
                        limited_by_air_capacity
                    ),
                    "air_outlet_temp_c": zone_out_t,
                    "air_outlet_rh_pct": zone_out_rh,
                    "air_outlet_humidity_ratio_g_kg": (
                        zone_out_w * 1000.0
                    ),
                }
            )

            t_air = zone_out_t
            w_air = zone_out_w

        removed_total_this_step = (
            removed_path_this_step * n_parallel
        )

        total_removed_interval[pos] = (
            removed_total_this_step
        )

        removal_rate_kg_h[pos] = (
            removed_total_this_step / dt_h
        )

        outlet_t[pos] = t_air
        outlet_w[pos] = w_air
        outlet_rh[pos] = (
            relative_humidity_scalar_pct(
                t_air,
                w_air,
                p_kpa,
            )
        )

        avg_x_end[pos] = float(x_zone.mean())
        avg_wb_end[pos] = (
            avg_x_end[pos]
            / (1.0 + avg_x_end[pos])
            * 100.0
        )

        all_zones_target[pos] = bool(
            np.all(
                x_zone
                <= float(target_x_db) + 1e-12
            )
        )

    result["zonal_average_x_start_db_kg_kg"] = avg_x_start
    result["zonal_average_x_end_db_kg_kg"] = avg_x_end

    result["zonal_average_moisture_end_wb_pct"] = (
        avg_wb_end
    )

    result["actual_water_removed_interval_kg"] = (
        total_removed_interval
    )

    result["actual_water_removal_rate_kg_h"] = (
        removal_rate_kg_h
    )

    result["active_drying_command"] = active_drying
    result["all_zones_target_reached"] = (
        all_zones_target
    )

    result["page_reference_flow_area_per_path_m2"] = area_path
    result["parallel_air_path_count"] = n_parallel
    result["page_reference_flow_area_total_m2"] = area_total

    result["fan_volume_flow_per_path_m3_h"] = (
        path_air_volume_flow_m3_h
    )

    result["fan_volume_flow_total_m3_h"] = (
        total_air_volume_flow_m3_h
    )

    result["dry_air_mass_flow_per_path_kg_h"] = (
        path_dry_air_mass_flow_kg_h
    )

    result["dry_air_mass_flow_total_kg_h"] = (
        total_dry_air_mass_flow_kg_h
    )

    result["zonal_air_inlet_temp_c"] = inlet_t
    result["zonal_air_outlet_temp_c"] = outlet_t

    result["zonal_air_inlet_rh_pct"] = inlet_rh
    result["zonal_air_outlet_rh_pct"] = outlet_rh

    result["zonal_air_inlet_humidity_ratio_kg_kg"] = (
        inlet_w
    )

    result["zonal_air_outlet_humidity_ratio_kg_kg"] = (
        outlet_w
    )

    result["zonal_air_outlet_humidity_ratio_g_kg"] = (
        outlet_w * 1000.0
    )

    result["air_capacity_limited_interval"] = (
        capacity_limited_interval
    )

    result[
        "source_initial_moisture_extrapolation_interval"
    ] = source_moisture_extrapolation_interval

    result[
        "page_rh_extrapolation_interval"
    ] = page_rh_extrapolation_interval

    result["unusable_zone_interval"] = (
        unusable_zone_interval
    )

    zone_df = pd.DataFrame(zone_records)

    final_avg_x = float(x_zone.mean())
    final_avg_wb = (
        final_avg_x
        / (1.0 + final_avg_x)
        * 100.0
    )

    total_removed = float(
        total_removed_interval.sum()
    )

    positive_rates = result.loc[
        result["actual_water_removal_rate_kg_h"] > 0,
        "actual_water_removal_rate_kg_h",
    ]

    positive_air_total = result.loc[
        result["fan_volume_flow_total_m3_h"] > 0,
        "fan_volume_flow_total_m3_h",
    ]

    positive_air_path = result.loc[
        result["fan_volume_flow_per_path_m3_h"] > 0,
        "fan_volume_flow_per_path_m3_h",
    ]

    target_reached = bool(
        np.all(
            x_zone <= float(target_x_db) + 1e-12
        )
    )

    target_time = None

    if result["all_zones_target_reached"].any():
        first_target_pos = int(
            np.flatnonzero(
                result[
                    "all_zones_target_reached"
                ].to_numpy()
            )[0]
        )

        if "time_local" in result.columns:
            try:
                target_time_start = pd.to_datetime(
                    result.iloc[first_target_pos]["time_local"]
                )
                target_time = str(
                    target_time_start
                    + pd.Timedelta(minutes=int(step_minutes))
                )
            except Exception:
                target_time = str(
                    result.iloc[first_target_pos]["time_local"]
                )
        else:
            try:
                target_time_start = pd.to_datetime(
                    result.index[first_target_pos]
                )
                target_time = str(
                    target_time_start
                    + pd.Timedelta(minutes=int(step_minutes))
                )
            except Exception:
                target_time = str(
                    result.index[first_target_pos]
                )

    summary = {
        "source_initial_x_db": source_initial_x_db,
        "source_initial_x_uncertainty": (
            source_initial_x_uncertainty
        ),
        "source_upper_observed_x_db": (
            source_upper_observed_x_db
        ),
        "source_initial_wb_pct": (
            source_initial_x_db
            / (1.0 + source_initial_x_db)
            * 100.0
        ),
        "model_initial_x_db": float(initial_x_db),
        "model_initial_wb_pct": (
            float(initial_x_db)
            / (1.0 + float(initial_x_db))
            * 100.0
        ),
        "initial_moisture_extrapolation": bool(
            initial_x_db > source_upper_observed_x_db
        ),
        "zone_count": int(zone_count),
        "parallel_path_count": n_parallel,
        "active_flow_area_per_path_m2": area_path,
        "active_flow_area_total_m2": area_total,
        "final_average_x_db": final_avg_x,
        "final_average_wb_pct": final_avg_wb,
        "total_water_removed_kg": total_removed,
        "mean_actual_removal_rate_kg_h": (
            float(positive_rates.mean())
            if not positive_rates.empty
            else 0.0
        ),
        "max_actual_removal_rate_kg_h": (
            float(positive_rates.max())
            if not positive_rates.empty
            else 0.0
        ),
        "mean_fan_flow_total_m3_h": (
            float(positive_air_total.mean())
            if not positive_air_total.empty
            else 0.0
        ),
        "mean_fan_flow_per_path_m3_h": (
            float(positive_air_path.mean())
            if not positive_air_path.empty
            else 0.0
        ),
        "target_reached": target_reached,
        "target_time": target_time,
        "source_extrapolated_removed_kg": (
            float(source_extrapolated_removed_kg)
        ),
        "source_extrapolated_removed_fraction_pct": (
            100.0
            * source_extrapolated_removed_kg
            / total_removed
            if total_removed > 0
            else 0.0
        ),
        "air_capacity_limited_intervals": int(
            capacity_limited_interval.sum()
        ),
        "air_capacity_limited_water_difference_kg": (
            float(total_capacity_limited_kg)
        ),
        "page_rh_extrapolated_intervals": int(
            page_rh_extrapolation_interval.sum()
        ),
        "unusable_intervals": int(
            unusable_zone_interval.sum()
        ),
    }

    return result, zone_df, summary


def evaluate_drying_performance_stage16(
    coupled_profile: pd.DataFrame,
    target_profile: pd.DataFrame,
    water_to_remove_kg: float,
    step_minutes: int,
) -> tuple[pd.DataFrame, dict[str, float | int | bool | str | None]]:
    """
    Пункт 16. Перевірка забезпечення потрібної швидкості
    видалення води.

    Порівнюються:
    - фактична зональна кінетика з етапу 15;
    - цільова траєкторія з етапу 10.

    Важливо:
    миттєва швидкість після дострокового досягнення кінцевої
    вологості не трактується як "дефіцит", оскільки після виконання
    технологічної цілі активне сушіння вже не потрібне.

    Основним критерієм є накопичувальне виконання графіка:
        ΔmΣ(t) = mфакт,Σ(t) - mціль,Σ(t)

    Якщо ΔmΣ < 0 до моменту досягнення цілі, модель відстає від
    цільового графіка.
    """
    import numpy as np

    required_actual = {
        "actual_water_removed_interval_kg",
        "actual_water_removal_rate_kg_h",
        "zonal_average_moisture_end_wb_pct",
        "all_zones_target_reached",
    }

    required_target = {
        "target_water_removed_interval_kg",
        "required_moisture_removal_rate_kg_h",
        "target_cumulative_water_removed_kg",
        "target_product_moisture_wb_pct",
        "operating_mode",
    }

    missing_actual = required_actual - set(coupled_profile.columns)
    missing_target = required_target - set(target_profile.columns)

    if missing_actual:
        raise ValueError(
            "В етапі 15 відсутні колонки: "
            + ", ".join(sorted(missing_actual))
        )

    if missing_target:
        raise ValueError(
            "У цільовому профілі етапу 10 відсутні колонки: "
            + ", ".join(sorted(missing_target))
        )

    if len(coupled_profile) != len(target_profile):
        raise ValueError(
            "Фактичний і цільовий часові ряди мають різну "
            "кількість інтервалів."
        )

    if water_to_remove_kg <= 0:
        raise ValueError(
            "Маса води до видалення повинна бути більшою за нуль."
        )

    dt_h = float(step_minutes) / 60.0
    tolerance_kg = max(1e-9, water_to_remove_kg * 1e-6)

    result = pd.DataFrame(index=coupled_profile.index)

    if "time_local" in coupled_profile.columns:
        result["time_local"] = coupled_profile["time_local"].to_numpy()

    result["operating_mode"] = (
        target_profile["operating_mode"].to_numpy()
    )

    result["required_rate_kg_h"] = pd.to_numeric(
        target_profile["required_moisture_removal_rate_kg_h"],
        errors="coerce",
    ).fillna(0.0).to_numpy()

    result["actual_rate_kg_h"] = pd.to_numeric(
        coupled_profile["actual_water_removal_rate_kg_h"],
        errors="coerce",
    ).fillna(0.0).to_numpy()

    result["rate_difference_kg_h"] = (
        result["actual_rate_kg_h"]
        - result["required_rate_kg_h"]
    )

    result["target_removed_interval_kg"] = pd.to_numeric(
        target_profile["target_water_removed_interval_kg"],
        errors="coerce",
    ).fillna(0.0).to_numpy()

    result["actual_removed_interval_kg"] = pd.to_numeric(
        coupled_profile["actual_water_removed_interval_kg"],
        errors="coerce",
    ).fillna(0.0).to_numpy()

    result["target_cumulative_removed_kg"] = pd.to_numeric(
        target_profile["target_cumulative_water_removed_kg"],
        errors="coerce",
    ).fillna(0.0).to_numpy()

    result["actual_cumulative_removed_kg"] = (
        result["actual_removed_interval_kg"]
        .cumsum()
        .clip(upper=water_to_remove_kg)
    )

    result["cumulative_margin_kg"] = (
        result["actual_cumulative_removed_kg"]
        - result["target_cumulative_removed_kg"]
    )

    result["target_moisture_wb_pct"] = pd.to_numeric(
        target_profile["target_product_moisture_wb_pct"],
        errors="coerce",
    ).to_numpy()

    result["actual_moisture_wb_pct"] = pd.to_numeric(
        coupled_profile["zonal_average_moisture_end_wb_pct"],
        errors="coerce",
    ).to_numpy()

    target_reached_series = (
        coupled_profile["all_zones_target_reached"]
        .fillna(False)
        .astype(bool)
        .to_numpy()
    )

    result["actual_target_reached"] = target_reached_series

    # "Відставання" перевіряємо лише до фактичного виконання цілі.
    if target_reached_series.any():
        first_reached_pos = int(
            np.flatnonzero(target_reached_series)[0]
        )
    else:
        first_reached_pos = len(result) - 1

    before_or_at_completion = (
        np.arange(len(result)) <= first_reached_pos
    )

    result["behind_target_schedule"] = (
        (
            result["cumulative_margin_kg"].to_numpy()
            < -tolerance_kg
        )
        & before_or_at_completion
    )

    result["schedule_status"] = "випередження/виконання"

    result.loc[
        result["behind_target_schedule"],
        "schedule_status",
    ] = "відставання"

    result.loc[
        result["actual_target_reached"],
        "schedule_status",
    ] = "кінцева вологість досягнута"

    active_target_mask = (
        result["required_rate_kg_h"] > 0
    )

    active_actual_mask = (
        result["actual_removed_interval_kg"] > tolerance_kg
    )

    required_active_hours = (
        int(active_target_mask.sum()) * dt_h
    )

    actual_active_hours = (
        int(active_actual_mask.sum()) * dt_h
    )

    required_average_rate = (
        water_to_remove_kg / required_active_hours
        if required_active_hours > 0
        else float("nan")
    )

    actual_total_removed = float(
        result["actual_removed_interval_kg"].sum()
    )

    actual_average_rate = (
        actual_total_removed / actual_active_hours
        if actual_active_hours > 0
        else 0.0
    )

    productivity_factor = (
        actual_average_rate / required_average_rate
        if required_average_rate > 0
        else float("nan")
    )

    productivity_reserve_pct = (
        (productivity_factor - 1.0) * 100.0
        if np.isfinite(productivity_factor)
        else float("nan")
    )

    active_time_reserve_h = (
        required_active_hours - actual_active_hours
    )

    completion_criterion_met = bool(
        actual_total_removed
        >= water_to_remove_kg - tolerance_kg
    )

    behind_intervals = int(
        result["behind_target_schedule"].sum()
    )

    minimum_cumulative_margin = float(
        result.loc[
            before_or_at_completion,
            "cumulative_margin_kg",
        ].min()
    )

    maximum_cumulative_lead = float(
        result["cumulative_margin_kg"].max()
    )

    # Completion clock time:
    # row timestamp is the START of the last calculation interval,
    # therefore add Δt to obtain the end of the interval.
    completion_time = None

    if completion_criterion_met and target_reached_series.any():
        completion_row = coupled_profile.iloc[first_reached_pos]

        if "time_local" in coupled_profile.columns:
            try:
                completion_start = pd.to_datetime(
                    completion_row["time_local"]
                )
                completion_time = str(
                    completion_start
                    + pd.Timedelta(minutes=int(step_minutes))
                )
            except Exception:
                completion_time = None
        else:
            try:
                completion_start = pd.to_datetime(
                    coupled_profile.index[first_reached_pos]
                )
                completion_time = str(
                    completion_start
                    + pd.Timedelta(minutes=int(step_minutes))
                )
            except Exception:
                completion_time = None

    summary = {
        "water_to_remove_kg": float(water_to_remove_kg),
        "actual_total_removed_kg": actual_total_removed,
        "required_active_hours": float(required_active_hours),
        "actual_active_hours": float(actual_active_hours),
        "required_average_rate_kg_h": float(required_average_rate),
        "actual_average_rate_kg_h": float(actual_average_rate),
        "productivity_factor": float(productivity_factor),
        "productivity_reserve_pct": float(productivity_reserve_pct),
        "active_time_reserve_h": float(active_time_reserve_h),
        "completion_criterion_met": completion_criterion_met,
        "completion_time": completion_time,
        "behind_schedule_intervals": behind_intervals,
        "minimum_cumulative_margin_kg": minimum_cumulative_margin,
        "maximum_cumulative_lead_kg": maximum_cumulative_lead,
        "schedule_never_behind_until_completion": (
            behind_intervals == 0
        ),
    }

    return result, summary


def calculate_air_heating_demand_stage17(
    coupled_profile: pd.DataFrame,
    step_minutes: int,
) -> tuple[pd.DataFrame, dict[str, float | int]]:
    """
    Пункт 17. Теплота на нагрівання сушильного агента.

    Розраховується теплова потужність, необхідна лише для
    чутливого нагрівання зовнішнього вологого повітря до заданої
    температури сушіння перед входом у сушильну камеру.

    Перед нагріванням і після нього вологовміст d вважається
    незмінним:

        d_heat,out = d_amb

    Ентальпія вологого повітря:
        h = 1.006*T + d*(2501 + 1.86*T)
        [кДж/кг сухого повітря]

    Потрібна теплова потужність:
        Qdot_air = mdot_da * (h_dry - h_amb)

    де mdot_da береться у кг сухого повітря/с.
    Результат Qdot_air отримується у кВт.

    Важливо:
    це лише теплота на нагрівання сушильного агента.
    Тут ще НЕ враховані:
    - теплота випаровування вологи;
    - нагрівання продукту;
    - нагрівання конструкцій;
    - теплові втрати;
    - рекуперація.

    Температура сушіння поки є заданою цільовою температурою.
    Реальна можливість забезпечити її сонячним колектором,
    акумулятором та ТЕН буде перевірятися на наступних етапах.
    """
    import numpy as np

    required = {
        "T2M",
        "humidity_ratio_kg_kg",
        "drying_air_temperature_c",
        "dry_air_mass_flow_total_kg_h",
        "active_drying_command",
    }

    missing = required - set(coupled_profile.columns)
    if missing:
        raise ValueError(
            "Для етапу 17 відсутні параметри: "
            + ", ".join(sorted(missing))
        )

    if step_minutes <= 0:
        raise ValueError(
            "Крок моделювання має бути більшим за нуль."
        )

    result = coupled_profile.copy()

    t_amb = pd.to_numeric(
        result["T2M"],
        errors="coerce",
    )

    d = pd.to_numeric(
        result["humidity_ratio_kg_kg"],
        errors="coerce",
    )

    t_dry = pd.to_numeric(
        result["drying_air_temperature_c"],
        errors="coerce",
    )

    mdot_da_kg_h = pd.to_numeric(
        result["dry_air_mass_flow_total_kg_h"],
        errors="coerce",
    ).fillna(0.0)

    active = (
        result["active_drying_command"]
        .fillna(False)
        .astype(bool)
    )

    # Enthalpy before and after теплота на нагріванняing.
    h_amb = moist_air_enthalpy_kj_kg_da(
        temperature_c=t_amb,
        humidity_ratio_kg_kg=d,
    )
    h_amb.index = result.index

    h_dry = moist_air_enthalpy_kj_kg_da(
        temperature_c=t_dry,
        humidity_ratio_kg_kg=d,
    )
    h_dry.index = result.index

    delta_h = h_dry - h_amb

    # Equivalent humid-air specific heat per kg dry air.
    cp_moist_air = 1.006 + 1.86 * d

    delta_t = t_dry - t_amb

    mdot_da_kg_s = mdot_da_kg_h / 3600.0

    # Signed thermal power. Positive => heating required.
    qdot_signed_kw = (
        mdot_da_kg_s * delta_h
    )

    # Only active drying intervals require this heating in the
    # current stage. Negative values (ambient hotter than target)
    # are not counted as heating demand.
    qdot_heating_kw = qdot_signed_kw.where(
        active,
        0.0,
    )

    qdot_heating_kw = qdot_heating_kw.clip(
        lower=0.0
    )

    qdot_cooling_equivalent_kw = (
        (-qdot_signed_kw)
        .where(active, 0.0)
        .clip(lower=0.0)
    )

    dt_h = float(step_minutes) / 60.0

    heat_energy_kwh_interval = (
        qdot_heating_kw * dt_h
    )

    cumulative_heat_energy_kwh = (
        heat_energy_kwh_interval.cumsum()
    )

    # Diagnostic cross-check using cp*DeltaT.
    qdot_cp_check_kw = (
        mdot_da_kg_s
        * cp_moist_air
        * delta_t
    ).where(
        active,
        0.0,
    )

    qdot_cp_check_kw = qdot_cp_check_kw.clip(
        lower=0.0
    )

    check_difference_kw = (
        qdot_heating_kw
        - qdot_cp_check_kw
    )

    result["air_heating_ambient_temp_c"] = t_amb
    result["air_heating_target_temp_c"] = t_dry
    result["air_heating_delta_t_c"] = delta_t

    result["air_heating_humidity_ratio_kg_kg"] = d

    result["air_heating_cp_kj_kg_da_k"] = (
        cp_moist_air
    )

    result["air_heating_h_ambient_kj_kg_da"] = (
        h_amb
    )

    result["air_heating_h_target_kj_kg_da"] = (
        h_dry
    )

    result["air_heating_delta_h_kj_kg_da"] = (
        delta_h
    )

    result["air_heating_dry_air_mass_flow_kg_h"] = (
        mdot_da_kg_h
    )

    result["air_heating_power_kw"] = (
        qdot_heating_kw
    )

    result["air_cooling_equivalent_power_kw"] = (
        qdot_cooling_equivalent_kw
    )

    result["air_heating_energy_kwh_interval"] = (
        heat_energy_kwh_interval
    )

    result["air_heating_energy_kwh_cumulative"] = (
        cumulative_heat_energy_kwh
    )

    result["air_heating_cp_check_kw"] = (
        qdot_cp_check_kw
    )

    result["air_heating_balance_check_kw"] = (
        check_difference_kw
    )

    active_heating = result.loc[
        result["air_heating_power_kw"] > 0
    ]

    total_heat_kwh = float(
        result["air_heating_energy_kwh_interval"].sum()
    )

    peak_heat_kw = (
        float(
            active_heating[
                "air_heating_power_kw"
            ].max()
        )
        if not active_heating.empty
        else 0.0
    )

    mean_heat_kw = (
        float(
            active_heating[
                "air_heating_power_kw"
            ].mean()
        )
        if not active_heating.empty
        else 0.0
    )

    mean_delta_t = (
        float(
            active_heating[
                "air_heating_delta_t_c"
            ].mean()
        )
        if not active_heating.empty
        else 0.0
    )

    mean_delta_h = (
        float(
            active_heating[
                "air_heating_delta_h_kj_kg_da"
            ].mean()
        )
        if not active_heating.empty
        else 0.0
    )

    active_heating_hours = (
        int((result["air_heating_power_kw"] > 0).sum())
        * dt_h
    )

    cooling_intervals = int(
        (
            result["air_cooling_equivalent_power_kw"]
            > 0
        ).sum()
    )

    max_balance_error_kw = float(
        result["air_heating_balance_check_kw"]
        .abs()
        .max()
    )

    specific_heat_per_removed_water = float("nan")

    if (
        "actual_water_removed_interval_kg"
        in result.columns
    ):
        removed_water = float(
            pd.to_numeric(
                result["actual_water_removed_interval_kg"],
                errors="coerce",
            )
            .fillna(0.0)
            .sum()
        )

        if removed_water > 0:
            specific_heat_per_removed_water = (
                total_heat_kwh / removed_water
            )

    summary = {
        "total_air_heating_energy_kwh": (
            total_heat_kwh
        ),
        "peak_air_heating_power_kw": (
            peak_heat_kw
        ),
        "mean_air_heating_power_kw": (
            mean_heat_kw
        ),
        "active_air_heating_hours": (
            float(active_heating_hours)
        ),
        "mean_air_heating_delta_t_c": (
            mean_delta_t
        ),
        "mean_air_heating_delta_h_kj_kg_da": (
            mean_delta_h
        ),
        "cooling_intervals": cooling_intervals,
        "max_enthalpy_cp_check_error_kw": (
            max_balance_error_kw
        ),
        "specific_air_heating_kwh_per_kg_removed_water": (
            specific_heat_per_removed_water
        ),
    }

    return result, summary


def calculate_evaporation_energy_stage18(
    coupled_profile: pd.DataFrame,
    zone_profile: pd.DataFrame,
    step_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int]]:
    """
    Пункт 18. Енергія, пов'язана з фазовим переходом води.

    Для кожної зони:
        h_g(T)  ≈ 2501 + 1.86*T       [кДж/кг води]
        h_f(T)  ≈ 4.186*T             [кДж/кг води]
        h_fg(T) = h_g - h_f
                ≈ 2501 - 2.326*T      [кДж/кг води]

    Як тимчасову температуру фазового переходу до розрахунку
    температури продукту (п.19) використовуємо середню температуру
    сушильного агента в межах відповідної зони:

        T_ref = (T_air,in + T_air,out)/2

    Тоді:
        Q_evap,zone = Δm_w * h_fg(T_ref)

    і середня потужність за часовий крок:
        Qdot_evap = Q_evap / Δt

    ВАЖЛИВО:
    Q_evap на цьому етапі є окремою енергетичною характеристикою
    фазового переходу. Вона НЕ додається автоматично до теплоти
    попереднього нагрівання повітря з п.17, оскільки в зональній
    моделі випаровування вже супроводжується зміною ентальпійного
    стану сушильного агента. Остаточний зовнішній тепловий баланс
    буде сформовано після розрахунку всіх складових.

    Після появи T_product(t) у п.19 цей розрахунок слід уточнити,
    використавши температуру продукту/поверхні замість T_ref.
    """
    import numpy as np

    required_main = {
        "actual_water_removed_interval_kg",
        "active_drying_command",
    }

    required_zone = {
        "time_position",
        "zone",
        "actual_water_removed_total_kg",
        "air_inlet_temp_c",
        "air_outlet_temp_c",
    }

    missing_main = required_main - set(coupled_profile.columns)
    missing_zone = required_zone - set(zone_profile.columns)

    if missing_main:
        raise ValueError(
            "Для етапу 18 у часовому профілі відсутні параметри: "
            + ", ".join(sorted(missing_main))
        )

    if missing_zone:
        raise ValueError(
            "Для етапу 18 у зональному профілі відсутні параметри: "
            + ", ".join(sorted(missing_zone))
        )

    if step_minutes <= 0:
        raise ValueError(
            "Крок моделювання має бути більшим за нуль."
        )

    zone_result = zone_profile.copy()

    zone_result["evaporation_reference_temp_c"] = (
        pd.to_numeric(
            zone_result["air_inlet_temp_c"],
            errors="coerce",
        )
        + pd.to_numeric(
            zone_result["air_outlet_temp_c"],
            errors="coerce",
        )
    ) / 2.0

    t_ref = zone_result["evaporation_reference_temp_c"]

    # Approximate liquid-water enthalpy relative to 0 °C.
    zone_result["liquid_water_enthalpy_kj_kg"] = (
        4.186 * t_ref
    )

    # ASHRAE approximate water-vapour enthalpy relative to 0 °C.
    zone_result["water_vapour_enthalpy_kj_kg"] = (
        2501.0 + 1.86 * t_ref
    )

    zone_result["latent_heat_vaporization_kj_kg"] = (
        zone_result["water_vapour_enthalpy_kj_kg"]
        - zone_result["liquid_water_enthalpy_kj_kg"]
    )

    removed_zone_kg = pd.to_numeric(
        zone_result["actual_water_removed_total_kg"],
        errors="coerce",
    ).fillna(0.0)

    zone_result["evaporation_energy_kj"] = (
        removed_zone_kg
        * zone_result["latent_heat_vaporization_kj_kg"]
    )

    zone_result["evaporation_energy_kwh"] = (
        zone_result["evaporation_energy_kj"] / 3600.0
    )

    dt_s = float(step_minutes) * 60.0

    zone_result["evaporation_power_kw"] = (
        zone_result["evaporation_energy_kj"] / dt_s
    )

    # -----------------------------------------------------------------
    # Aggregate all zones to the model time step.
    # -----------------------------------------------------------------
    grouped = (
        zone_result
        .groupby("time_position", sort=True)
        .agg(
            evaporation_water_removed_kg=(
                "actual_water_removed_total_kg",
                "sum",
            ),
            evaporation_energy_kj=(
                "evaporation_energy_kj",
                "sum",
            ),
            evaporation_energy_kwh=(
                "evaporation_energy_kwh",
                "sum",
            ),
        )
    )

    # Water-removal-weighted reference temperature and h_fg.
    weighted_rows = []

    for time_position, group in zone_result.groupby(
        "time_position",
        sort=True,
    ):
        weights = pd.to_numeric(
            group["actual_water_removed_total_kg"],
            errors="coerce",
        ).fillna(0.0)

        weight_sum = float(weights.sum())

        if weight_sum > 0:
            weighted_t = float(
                (
                    group["evaporation_reference_temp_c"]
                    * weights
                ).sum()
                / weight_sum
            )

            weighted_hfg = float(
                (
                    group["latent_heat_vaporization_kj_kg"]
                    * weights
                ).sum()
                / weight_sum
            )
        else:
            weighted_t = float("nan")
            weighted_hfg = float("nan")

        weighted_rows.append(
            {
                "time_position": int(time_position),
                "evaporation_reference_temp_c": weighted_t,
                "latent_heat_vaporization_kj_kg": weighted_hfg,
            }
        )

    weighted_df = (
        pd.DataFrame(weighted_rows)
        .set_index("time_position")
        if weighted_rows
        else pd.DataFrame()
    )

    grouped = grouped.join(
        weighted_df,
        how="left",
    )

    grouped["evaporation_power_kw"] = (
        grouped["evaporation_energy_kj"] / dt_s
    )

    result = coupled_profile.copy()

    result["time_position"] = range(len(result))

    grouped_for_merge = grouped.reset_index()

    result = result.merge(
        grouped_for_merge,
        on="time_position",
        how="left",
        suffixes=("", "_stage18"),
    )

    # Restore the real local-time axis after merge(), because pandas
    # otherwise replaces the datetime index with a numeric RangeIndex.
    if "time_local" in result.columns:
        result["time_local"] = pd.to_datetime(
            result["time_local"],
            errors="coerce",
        )
        if result["time_local"].notna().any():
            result = result.set_index(
                "time_local",
                drop=False,
            )

    numeric_fill_zero = [
        "evaporation_water_removed_kg",
        "evaporation_energy_kj",
        "evaporation_energy_kwh",
        "evaporation_power_kw",
    ]

    for col in numeric_fill_zero:
        result[col] = pd.to_numeric(
            result[col],
            errors="coerce",
        ).fillna(0.0)

    result["evaporation_energy_kwh_cumulative"] = (
        result["evaporation_energy_kwh"].cumsum()
    )

    # Cross-check against water removed in the main stage-15 profile.
    result["evaporation_water_balance_error_kg"] = (
        result["evaporation_water_removed_kg"]
        - pd.to_numeric(
            result["actual_water_removed_interval_kg"],
            errors="coerce",
        ).fillna(0.0)
    )

    total_removed_kg = float(
        result["evaporation_water_removed_kg"].sum()
    )

    total_evap_kwh = float(
        result["evaporation_energy_kwh"].sum()
    )

    positive = result.loc[
        result["evaporation_water_removed_kg"] > 0
    ]

    peak_evap_power_kw = (
        float(positive["evaporation_power_kw"].max())
        if not positive.empty
        else 0.0
    )

    mean_evap_power_kw = (
        float(positive["evaporation_power_kw"].mean())
        if not positive.empty
        else 0.0
    )

    weighted_mean_hfg = (
        float(
            zone_result["evaporation_energy_kj"].sum()
            / total_removed_kg
        )
        if total_removed_kg > 0
        else float("nan")
    )

    weights_all = pd.to_numeric(
        zone_result["actual_water_removed_total_kg"],
        errors="coerce",
    ).fillna(0.0)

    weighted_mean_tref = (
        float(
            (
                zone_result["evaporation_reference_temp_c"]
                * weights_all
            ).sum()
            / weights_all.sum()
        )
        if float(weights_all.sum()) > 0
        else float("nan")
    )

    specific_evap_kwh_per_kg = (
        total_evap_kwh / total_removed_kg
        if total_removed_kg > 0
        else float("nan")
    )

    max_water_balance_error_kg = float(
        result["evaporation_water_balance_error_kg"]
        .abs()
        .max()
    )

    summary = {
        "total_water_evaporated_kg": total_removed_kg,
        "total_evaporation_energy_kwh": total_evap_kwh,
        "peak_evaporation_power_kw": peak_evap_power_kw,
        "mean_evaporation_power_kw": mean_evap_power_kw,
        "weighted_mean_reference_temp_c": weighted_mean_tref,
        "weighted_mean_latent_heat_kj_kg": weighted_mean_hfg,
        "specific_evaporation_energy_kwh_per_kg": (
            specific_evap_kwh_per_kg
        ),
        "max_water_balance_error_kg": (
            max_water_balance_error_kg
        ),
    }

    return result, zone_result, summary


def wheat_moist_specific_heat_kj_kg_k(
    moisture_wb_fraction,
    dry_matter_cp_kj_kg_k: float = 1.550,
    water_cp_kj_kg_k: float = 4.186,
):
    """
    Specific heat capacity of moist wheat as a mass-weighted mixture:

        cp,wheat = (1 - w) * cp,dry + w * cp,water

    where w is moisture fraction on wet basis.

    The dry-matter value cp,dry = 1.550 kJ/(kg·K) is taken from:
    Kharchenko Y., Chornyi V., Sharan A. (2020),
    "Influence of water temperature and moisture increase on wheat
    temperature during moistening", Ukrainian Journal of Food Science,
    8(1), 58–67, DOI 10.24263/2310-1008-2020-8-1-7.

    Water cp is taken as 4.186 kJ/(kg·K) in the current temperature
    range.

    This function gives a thermophysical property; it does NOT solve
    the transient temperature of the grain.
    """
    import numpy as np

    w = pd.Series(
        moisture_wb_fraction,
        dtype="float64",
    )

    w = w.clip(lower=0.0, upper=1.0)

    return (
        (1.0 - w) * float(dry_matter_cp_kj_kg_k)
        + w * float(water_cp_kj_kg_k)
    )


def calculate_product_sensible_heat_stage19(
    coupled_profile: pd.DataFrame,
    dry_matter_kg: float,
    initial_total_mass_kg: float,
    initial_x_db: float,
    target_x_db: float,
    initial_product_temp_c: float,
    reference_product_temp_c: float,
    active_drying_hours: float,
    dry_matter_cp_kj_kg_k: float = 1.550,
    water_cp_kj_kg_k: float = 4.186,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float]]:
    """
    Stage 19: теплота на нагрівання associated with warming the product.

    This stage does NOT invent a transient T_product(t), because the
    full product-temperature equation requires heat-transfer data
    (h_a-p, a_s, etc.) not yet justified.

    Instead, it calculates a transparent design heat requirement for
    warming the initial wet product from T_p,0 to a selected reference
    product temperature T_p,ref:

        Q_p,sens =
            [m_dry * cp,dry + m_w,0 * cp,w] * (T_p,ref - T_p,0)

    This is equivalent to:
        Q_p,sens = m_0 * cp,wet,0 * DeltaT

    The result is decomposed into:
    - dry matter теплота на нагрівання;
    - теплота на нагрівання of water that remains in the final product;
    - теплота на нагрівання of the water that is later evaporated.

    The latter is useful because h_fg in stage 18 contains latent heat
    at the phase-change temperature, but not the теплота на нагріванняing of
    liquid water from the initial product temperature up to that
    reference temperature.

    IMPORTANT:
    This stage produces an energy requirement / design estimate,
    not a validated dynamic product-temperature trajectory.
    """
    import numpy as np

    if dry_matter_kg <= 0:
        raise ValueError(
            "Маса сухої речовини має бути більшою за нуль."
        )

    if initial_total_mass_kg <= 0:
        raise ValueError(
            "Початкова маса продукту має бути більшою за нуль."
        )

    if target_x_db < 0 or initial_x_db < 0:
        raise ValueError(
            "Вологовміст продукту не може бути від'ємним."
        )

    delta_t = (
        float(reference_product_temp_c)
        - float(initial_product_temp_c)
    )

    if delta_t < 0:
        raise ValueError(
            "Референсна температура продукту має бути не нижчою "
            "за його початкову температуру."
        )

    water_initial_kg = (
        float(dry_matter_kg)
        * float(initial_x_db)
    )

    water_final_kg = (
        float(dry_matter_kg)
        * float(target_x_db)
    )

    water_removed_kg = max(
        0.0,
        water_initial_kg - water_final_kg,
    )

    final_product_mass_kg = (
        float(dry_matter_kg)
        + water_final_kg
    )

    w0_wb = (
        water_initial_kg
        / float(initial_total_mass_kg)
    )

    wf_wb = (
        water_final_kg
        / final_product_mass_kg
    )

    cp_initial = float(
        wheat_moist_specific_heat_kj_kg_k(
            pd.Series([w0_wb]),
            dry_matter_cp_kj_kg_k=dry_matter_cp_kj_kg_k,
            water_cp_kj_kg_k=water_cp_kj_kg_k,
        ).iloc[0]
    )

    cp_final = float(
        wheat_moist_specific_heat_kj_kg_k(
            pd.Series([wf_wb]),
            dry_matter_cp_kj_kg_k=dry_matter_cp_kj_kg_k,
            water_cp_kj_kg_k=water_cp_kj_kg_k,
        ).iloc[0]
    )

    q_dry_kj = (
        float(dry_matter_kg)
        * float(dry_matter_cp_kj_kg_k)
        * delta_t
    )

    q_water_initial_kj = (
        water_initial_kg
        * float(water_cp_kj_kg_k)
        * delta_t
    )

    q_water_final_kj = (
        water_final_kg
        * float(water_cp_kj_kg_k)
        * delta_t
    )

    q_removed_water_sensible_kj = (
        water_removed_kg
        * float(water_cp_kj_kg_k)
        * delta_t
    )

    q_total_kj = (
        q_dry_kj
        + q_water_initial_kj
    )

    q_total_kwh = (
        q_total_kj / 3600.0
    )

    q_final_product_only_kj = (
        q_dry_kj
        + q_water_final_kj
    )

    q_final_product_only_kwh = (
        q_final_product_only_kj / 3600.0
    )

    q_removed_water_sensible_kwh = (
        q_removed_water_sensible_kj / 3600.0
    )

    equivalent_mean_power_kw = (
        q_total_kwh / float(active_drying_hours)
        if active_drying_hours > 0
        else float("nan")
    )

    # -----------------------------------------------------------------
    # Property profile from the actual moisture history of stage 15.
    # This does not assume T_product(t); it only tracks how cp changes
    # as water is removed.
    # -----------------------------------------------------------------
    profile = coupled_profile.copy()

    if "zonal_average_moisture_end_wb_pct" not in profile.columns:
        raise ValueError(
            "Для етапу 19 відсутня фактична вологість продукту "
            "з етапу 15."
        )

    moisture_wb_fraction = (
        pd.to_numeric(
            profile["zonal_average_moisture_end_wb_pct"],
            errors="coerce",
        )
        / 100.0
    )

    profile[
        "product_moisture_wb_fraction_stage19"
    ] = moisture_wb_fraction

    profile[
        "product_specific_heat_kj_kg_k"
    ] = wheat_moist_specific_heat_kj_kg_k(
        moisture_wb_fraction,
        dry_matter_cp_kj_kg_k=dry_matter_cp_kj_kg_k,
        water_cp_kj_kg_k=water_cp_kj_kg_k,
    )

    x_actual = pd.to_numeric(
        profile["zonal_average_x_end_db_kg_kg"],
        errors="coerce",
    )

    profile[
        "product_water_mass_kg_stage19"
    ] = (
        float(dry_matter_kg) * x_actual
    )

    profile[
        "product_total_mass_kg_stage19"
    ] = (
        float(dry_matter_kg)
        + profile["product_water_mass_kg_stage19"]
    )

    profile[
        "product_initial_temperature_c_stage19"
    ] = float(initial_product_temp_c)

    profile[
        "product_reference_temperature_c_stage19"
    ] = float(reference_product_temp_c)

    # -----------------------------------------------------------------
    # Sensitivity of design теплота на нагрівання to the selected reference
    # product temperature.
    # -----------------------------------------------------------------
    if delta_t > 0:
        t_values = np.linspace(
            float(initial_product_temp_c),
            float(reference_product_temp_c),
            41,
        )
    else:
        t_values = np.array(
            [float(initial_product_temp_c)]
        )

    sensitivity = pd.DataFrame(
        {
            "product_reference_temp_c": t_values,
        }
    )

    sensitivity["delta_t_c"] = (
        sensitivity["product_reference_temp_c"]
        - float(initial_product_temp_c)
    )

    sensitivity[
        "product_sensible_heat_kwh"
    ] = (
        (
            float(dry_matter_kg)
            * float(dry_matter_cp_kj_kg_k)
            + water_initial_kg
            * float(water_cp_kj_kg_k)
        )
        * sensitivity["delta_t_c"]
        / 3600.0
    )

    summary = {
        "initial_product_temp_c": (
            float(initial_product_temp_c)
        ),
        "reference_product_temp_c": (
            float(reference_product_temp_c)
        ),
        "delta_t_c": float(delta_t),
        "dry_matter_cp_kj_kg_k": (
            float(dry_matter_cp_kj_kg_k)
        ),
        "water_cp_kj_kg_k": (
            float(water_cp_kj_kg_k)
        ),
        "initial_wet_product_cp_kj_kg_k": (
            cp_initial
        ),
        "final_wet_product_cp_kj_kg_k": (
            cp_final
        ),
        "water_initial_kg": (
            float(water_initial_kg)
        ),
        "water_final_kg": (
            float(water_final_kg)
        ),
        "water_removed_kg": (
            float(water_removed_kg)
        ),
        "dry_matter_sensible_heat_kwh": (
            q_dry_kj / 3600.0
        ),
        "initial_water_sensible_heat_kwh": (
            q_water_initial_kj / 3600.0
        ),
        "final_product_sensible_heat_kwh": (
            q_final_product_only_kwh
        ),
        "removed_water_sensible_heat_kwh": (
            q_removed_water_sensible_kwh
        ),
        "total_initial_product_sensible_heat_kwh": (
            q_total_kwh
        ),
        "equivalent_mean_power_kw": (
            float(equivalent_mean_power_kw)
        ),
        "active_drying_hours": (
            float(active_drying_hours)
        ),
    }

    return profile, sensitivity, summary



def calculate_construction_thermal_capacity_stage20(
    components_df: pd.DataFrame,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """
    Пункт 20. Теплова ємність конструкцій сушильної камери.

    Використовуються тільки підтверджувані параметри:
        m_i, c_p,i
    або
        m_i = rho_i * A_i * delta_i

    Для кожного елемента:
        C_i = m_i * c_p,i

    Сумарна теплова ємність:
        C_constr = sum(C_i)        [кДж/К]

    На цьому етапі НЕ задаються:
    - T_ref конструкції;
    - середня температура теплоізоляції;
    - тривалість нагрівання конструкції;
    - реальна теплота або потужність нагрівання.

    Пізніше, після отримання температурної динаміки:
        dQ_constr = sum(m_i*c_p,i*dT_i)
        Qdot_constr = sum(m_i*c_p,i*dT_i/dt)
    """

    required = {
        "include",
        "component",
        "mass_kg",
        "cp_kj_kg_k",
    }

    missing = required - set(components_df.columns)
    if missing:
        raise ValueError(
            "Для етапу 20 відсутні колонки: "
            + ", ".join(sorted(missing))
        )

    result = components_df.copy()

    result["include"] = (
        result["include"]
        .fillna(False)
        .astype(bool)
    )

    result["mass_kg"] = pd.to_numeric(
        result["mass_kg"],
        errors="coerce",
    )

    result["cp_kj_kg_k"] = pd.to_numeric(
        result["cp_kj_kg_k"],
        errors="coerce",
    )

    active = result["include"]

    if not active.any():
        raise ValueError(
            "Не вибрано жодного елемента конструкції. "
            "Увімкніть тільки ті елементи, для яких уже "
            "підтверджені маса/геометрія та cₚ матеріалу."
        )

    invalid = (
        active
        & (
            result["mass_kg"].isna()
            | (result["mass_kg"] <= 0)
            | result["cp_kj_kg_k"].isna()
            | (result["cp_kj_kg_k"] <= 0)
        )
    )

    if invalid.any():
        bad_names = (
            result.loc[invalid, "component"]
            .astype(str)
            .tolist()
        )

        raise ValueError(
            "Для активних елементів повинні бути "
            "підтверджені m > 0 та cₚ > 0: "
            + ", ".join(bad_names)
        )

    result["thermal_capacity_kj_k"] = (
        result["mass_kg"]
        * result["cp_kj_kg_k"]
    )

    result.loc[
        ~result["include"],
        "thermal_capacity_kj_k",
    ] = 0.0

    result["energy_per_1k_kwh"] = (
        result["thermal_capacity_kj_k"]
        / 3600.0
    )

    total_mass_kg = float(
        result.loc[
            result["include"],
            "mass_kg",
        ].sum()
    )

    total_capacity_kj_k = float(
        result["thermal_capacity_kj_k"].sum()
    )

    energy_per_1k_kwh = (
        total_capacity_kj_k / 3600.0
    )

    active_result = result.loc[
        result["include"]
    ].copy()

    if total_capacity_kj_k > 0:
        active_result["capacity_share_pct"] = (
            active_result["thermal_capacity_kj_k"]
            / total_capacity_kj_k
            * 100.0
        )
    else:
        active_result["capacity_share_pct"] = 0.0

    result["capacity_share_pct"] = 0.0
    result.loc[
        active_result.index,
        "capacity_share_pct",
    ] = active_result["capacity_share_pct"]

    weighted_cp_kj_kg_k = (
        float(
            (
                active_result["mass_kg"]
                * active_result["cp_kj_kg_k"]
            ).sum()
            / total_mass_kg
        )
        if total_mass_kg > 0
        else float("nan")
    )

    dominant_component = "—"
    dominant_share_pct = 0.0

    if not active_result.empty:
        dominant_idx = (
            active_result[
                "thermal_capacity_kj_k"
            ].idxmax()
        )
        dominant_component = str(
            active_result.loc[
                dominant_idx,
                "component",
            ]
        )
        dominant_share_pct = float(
            active_result.loc[
                dominant_idx,
                "capacity_share_pct",
            ]
        )

    summary = {
        "active_component_count": int(
            active_result.shape[0]
        ),
        "total_construction_mass_kg": total_mass_kg,
        "total_thermal_capacity_kj_k": total_capacity_kj_k,
        "energy_per_1k_kwh": energy_per_1k_kwh,
        "weighted_cp_kj_kg_k": weighted_cp_kj_kg_k,
        "dominant_component": dominant_component,
        "dominant_share_pct": dominant_share_pct,
    }

    return result, summary




def save_validated_construction_stage20(
    components_df: pd.DataFrame,
    mass_mode: str,
    *,
    raw_geometry_df: pd.DataFrame | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Validate first, then atomically save stage-20 inputs and outputs.

    A button press alone is not a successful calculation. In particular,
    stage 21 must never be told that the construction is ready until the
    active-component mass and heat-capacity checks have succeeded.
    """
    checked_components = upgrade_stage20_components_for_linkage(
        components_df
    )
    result, summary = calculate_construction_thermal_capacity_stage20(
        checked_components
    )

    # A valid change in construction invalidates all stage-21-dependent
    # calculations. Stages 21, 23 and 24 can then rebuild automatically
    # during the ordinary Streamlit rerun.
    dependent_keys = (
        "heat_loss_profile",
        "heat_loss_envelope",
        "heat_loss_summary",
        "heat_balance_profile",
        "heat_balance_scenarios",
        "heat_balance_ledger",
        "heat_balance_summary",
        "stage24_product_dynamic_profile",
        "stage24_product_dynamic_summary",
        "stage24_wall_dynamic_profile",
        "stage24_wall_node_profile",
        "stage24_wall_dynamic_summary",
        "stage24_corrected_heat_balance_profile",
        "stage24_corrected_heat_balance_scenarios",
        "stage24_corrected_heat_balance_summary",
    )
    for key in dependent_keys:
        st.session_state.pop(key, None)

    if mass_mode == "Розрахувати масу за геометрією і густиною":
        st.session_state["stage20_saved_geometry_components"] = (
            checked_components.copy()
        )
        if raw_geometry_df is not None:
            st.session_state["stage20_saved_geometry_components_raw"] = (
                raw_geometry_df.copy()
            )
    else:
        st.session_state["stage20_saved_direct_components"] = (
            checked_components.copy()
        )

    st.session_state["stage20_saved_components_active"] = (
        checked_components.copy()
    )
    st.session_state["stage20_saved_mass_mode"] = mass_mode
    st.session_state["construction_thermal_capacity_components"] = result
    st.session_state["construction_thermal_capacity_summary"] = summary
    return result, summary


def upgrade_stage20_components_for_linkage(
    df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Adds the stage-20/21 linkage fields to an older saved table
    without deleting previously entered values.
    """
    out = df.copy()

    defaults = {
        "element_role": "Внутрішній елемент",
        "assembly": "",
        "area_m2": 0.0,
        "thickness_mm": 0.0,
        "density_kg_m3": 0.0,
        "cp_kj_kg_k": 0.0,
        "thermal_conductivity_w_m_k": 0.0,
        "source_note": "",
    }

    for col, default in defaults.items():
        if col not in out.columns:
            out[col] = default

    # Migration of the names used in the previous version.
    component_text = (
        out["component"]
        .astype(str)
        .str.lower()
    )

    envelope_mask = (
        component_text.str.contains("корпус", na=False)
        | component_text.str.contains("теплоізоля", na=False)
        | component_text.str.contains("обшив", na=False)
        | component_text.str.contains("стін", na=False)
    )

    out.loc[
        envelope_mask
        & (
            out["element_role"].astype(str)
            == "Внутрішній елемент"
        ),
        "element_role",
    ] = "Шар огородження"

    out.loc[
        envelope_mask
        & (
            out["assembly"].astype(str).str.strip() == ""
        ),
        "assembly",
    ] = "Основне огородження"

    return out


def build_envelope_assemblies_stage21(
    construction_df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """
    Forms envelope assemblies directly from the saved stage-20 table.

    Only active rows with element_role == "Шар огородження"
    participate in the wall thermal-resistance calculation.

    For each assembly:
        R_layers = sum(delta_i / lambda_i)
        U_layers = 1 / R_layers

    U_layers is NOT the final air-to-air U-value because surface
    convective resistances are not yet included.
    """
    required = {
        "include",
        "component",
        "element_role",
        "assembly",
        "area_m2",
        "thickness_mm",
        "thermal_conductivity_w_m_k",
    }

    missing = required - set(construction_df.columns)
    if missing:
        raise ValueError(
            "Для зв'язку п.20→п.21 відсутні колонки: "
            + ", ".join(sorted(missing))
        )

    layers = construction_df.copy()

    layers["include"] = (
        layers["include"]
        .fillna(False)
        .astype(bool)
    )

    layers = layers.loc[
        layers["include"]
        & (
            layers["element_role"].astype(str)
            == "Шар огородження"
        )
    ].copy()

    if layers.empty:
        raise ValueError(
            "У п.20 не позначено жодного активного рядка "
            "як «Шар огородження»."
        )

    layers["assembly"] = (
        layers["assembly"]
        .fillna("")
        .astype(str)
        .str.strip()
    )

    if (layers["assembly"] == "").any():
        bad = layers.loc[
            layers["assembly"] == "",
            "component",
        ].astype(str).tolist()

        raise ValueError(
            "Для шарів огородження потрібно вказати вузол "
            "(наприклад «Основне огородження»): "
            + ", ".join(bad)
        )

    for col in [
        "area_m2",
        "thickness_mm",
        "thermal_conductivity_w_m_k",
    ]:
        layers[col] = pd.to_numeric(
            layers[col],
            errors="coerce",
        )

    invalid = (
        layers["area_m2"].isna()
        | (layers["area_m2"] <= 0)
        | layers["thickness_mm"].isna()
        | (layers["thickness_mm"] <= 0)
        | layers["thermal_conductivity_w_m_k"].isna()
        | (layers["thermal_conductivity_w_m_k"] <= 0)
    )

    if invalid.any():
        bad = layers.loc[
            invalid,
            "component",
        ].astype(str).tolist()

        raise ValueError(
            "Для розрахунку п.21 кожний активний шар огородження "
            "повинен мати A>0, δ>0 та λ>0: "
            + ", ".join(bad)
        )

    layers["thickness_m"] = (
        layers["thickness_mm"] / 1000.0
    )

    layers["layer_resistance_m2_k_w"] = (
        layers["thickness_m"]
        / layers["thermal_conductivity_w_m_k"]
    )

    assemblies = []

    for assembly_name, group in layers.groupby(
        "assembly",
        sort=False,
    ):
        areas = group["area_m2"].dropna()

        if areas.empty:
            raise ValueError(
                f"Для вузла «{assembly_name}» не визначено площу."
            )

        area_min = float(areas.min())
        area_max = float(areas.max())

        # All layers of one plane assembly must cover the same area.
        if abs(area_max - area_min) > 1e-6:
            raise ValueError(
                f"У вузлі «{assembly_name}» шари мають різні площі. "
                "Для послідовної багатошарової стінки площа шарів "
                "має бути однаковою. Якщо це окрема ділянка "
                "(наприклад двері), задайте її як окремий вузол."
            )

        area = float(areas.iloc[0])

        r_layers = float(
            group[
                "layer_resistance_m2_k_w"
            ].sum()
        )

        if r_layers <= 0:
            raise ValueError(
                f"Для вузла «{assembly_name}» сумарний опір шарів "
                "повинен бути більшим за нуль."
            )

        assemblies.append(
            {
                "assembly": assembly_name,
                "area_m2": area,
                "layer_count": int(len(group)),
                "r_layers_m2_k_w": r_layers,
                "u_layers_w_m2_k": 1.0 / r_layers,
            }
        )

    return layers, pd.DataFrame(assemblies)



def air_transport_properties_stage21(
    temperature_c,
    humidity_ratio_kg_kg,
    pressure_kpa,
) -> pd.DataFrame:
    """
    Допоміжні теплофізичні властивості вологого повітря для п.21.

    Густина визначається з уже використаної в моделі психрометрії.
    Динамічна в'язкість сухого повітря — за рівнянням Сазерленда.

    Для діапазону температур сушіння Pr приймається 0.71 як
    стандартне наближення для повітря. Теплопровідність визначається
    з k = mu * cp / Pr, щоб властивості залишались взаємоузгодженими.

    Це саме модель властивостей повітря, а не нові конструктивні
    вихідні дані користувача.
    """
    import numpy as np

    t_c = pd.Series(
        temperature_c,
        dtype="float64",
    )

    w = pd.Series(
        humidity_ratio_kg_kg,
        dtype="float64",
    ).clip(lower=0.0)

    p_kpa = pd.Series(
        pressure_kpa,
        dtype="float64",
    )

    t_k = t_c + 273.15

    # Sutherland equation for dynamic viscosity of air.
    mu0_pa_s = 1.716e-5
    t0_k = 273.15
    s_mu_k = 111.0

    mu_pa_s = (
        mu0_pa_s
        * (t_k / t0_k) ** 1.5
        * (t0_k + s_mu_k)
        / (t_k + s_mu_k)
    )

    rho_da = calculate_dry_air_density_kg_m3(
        temperature_c=t_c,
        humidity_ratio_kg_kg=w,
        pressure_kpa=p_kpa,
    )

    # kg moist air / m3 moist air
    rho_moist = rho_da * (1.0 + w)

    # Heat capacity per kg moist air.
    cp_moist_j_kg_k = (
        1006.0 + 1860.0 * w
    ) / (
        1.0 + w
    )

    pr = pd.Series(
        np.full(len(t_c), 0.71),
        index=t_c.index,
        dtype="float64",
    )

    k_w_m_k = (
        mu_pa_s
        * cp_moist_j_kg_k
        / pr
    )

    return pd.DataFrame(
        {
            "rho_kg_m3": rho_moist,
            "mu_pa_s": mu_pa_s,
            "cp_j_kg_k": cp_moist_j_kg_k,
            "prandtl": pr,
            "k_w_m_k": k_w_m_k,
        },
        index=t_c.index,
    )


def flat_plate_forced_convection_stage21(
    velocity_m_s,
    characteristic_length_m: float,
    temperature_c,
    humidity_ratio_kg_kg,
    pressure_kpa,
) -> pd.DataFrame:
    """
    Середній коефіцієнт примусової конвекції для обтікання
    плоскої поверхні повітрям.

    Re_L = rho * V * L / mu

    Для ламінарного режиму:
        Nu_L = 0.664 * Re_L^0.5 * Pr^(1/3)

    Для Re_L > 5e5 використовується стандартна кореляція
    для турбулентного обтікання пластини з ламінарною
    початковою ділянкою:
        Nu_L = (0.037*Re_L^0.8 - 871) * Pr^(1/3)

    h = Nu_L * k / L

    Якщо V <= 0 або параметри некоректні, h не вигадується,
    а повертається NaN.
    """
    import numpy as np

    if characteristic_length_m <= 0:
        raise ValueError(
            "Характерна довжина для конвекції має бути більшою за нуль."
        )

    v = pd.Series(
        velocity_m_s,
        dtype="float64",
    )

    props = air_transport_properties_stage21(
        temperature_c=temperature_c,
        humidity_ratio_kg_kg=humidity_ratio_kg_kg,
        pressure_kpa=pressure_kpa,
    )

    re_l = (
        props["rho_kg_m3"]
        * v
        * float(characteristic_length_m)
        / props["mu_pa_s"]
    )

    valid = (
        v.notna()
        & (v > 0)
        & re_l.notna()
        & (re_l > 0)
        & props["prandtl"].notna()
        & props["k_w_m_k"].notna()
    )

    nu = pd.Series(
        np.nan,
        index=v.index,
        dtype="float64",
    )

    laminar = valid & (re_l <= 5.0e5)
    turbulent = valid & (re_l > 5.0e5)

    nu.loc[laminar] = (
        0.664
        * re_l.loc[laminar] ** 0.5
        * props.loc[
            laminar,
            "prandtl",
        ] ** (1.0 / 3.0)
    )

    nu_turb = (
        (
            0.037
            * re_l.loc[turbulent] ** 0.8
            - 871.0
        )
        * props.loc[
            turbulent,
            "prandtl",
        ] ** (1.0 / 3.0)
    )

    # Correlation must not generate a negative Nu at transition.
    nu.loc[turbulent] = nu_turb.clip(lower=0.0)

    h = (
        nu
        * props["k_w_m_k"]
        / float(characteristic_length_m)
    )

    regime = pd.Series(
        "не визначено",
        index=v.index,
        dtype="object",
    )

    regime.loc[laminar] = "ламінарний"
    regime.loc[turbulent] = "турбулентний/перехідний"

    return pd.DataFrame(
        {
            "velocity_m_s": v,
            "reynolds": re_l,
            "nusselt": nu,
            "h_w_m2_k": h,
            "flow_regime": regime,
            "rho_kg_m3": props["rho_kg_m3"],
            "mu_pa_s": props["mu_pa_s"],
            "prandtl": props["prandtl"],
            "k_w_m_k": props["k_w_m_k"],
        },
        index=v.index,
    )



def calculate_transmission_heat_losses_stage21(
    coupled_profile: pd.DataFrame,
    zone_profile: pd.DataFrame,
    envelope_assemblies_df: pd.DataFrame,
    geometry: dict,
    step_minutes: int,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    dict[str, float | int | str],
]:
    """
    Пункт 21. Автоматичний розрахунок поверхневого теплообміну,
    U(t) та трансмісійних теплових втрат.

    Внутрішня сторона:
      - швидкість біля огородження оцінюється з повної об'ємної
        витрати вентилятора та геометричного перерізу камери;
      - характерна довжина = довжина основного шляху повітря.

    Зовнішня сторона:
      - використовується WS10M із NASA POWER;
      - корекція швидкості вітру з 10 м до висоти сушарки
        НЕ виконується, оскільки для неї потрібні додаткові
        параметри шорсткості/терену, яких у моделі немає;
      - характерна довжина приймається як найбільший зовнішній
        габарит камери. Це геометричне модельне наближення.

    Для кожного вузла:
      R_total,j(t) = 1/h_in(t) + R_layers,j + 1/h_out(t)
      U_j(t) = 1 / R_total,j(t)

    Загалом:
      UA_sum(t) = sum_j U_j(t) * A_j
      Qdot_loss(t) = UA_sum(t) * max(T_ch(t)-T_amb(t), 0)

    Якщо для якогось активного інтервалу неможливо визначити
    h_in або h_out (наприклад, V=0), остаточні втрати цього
    інтервалу не підміняються довільним числом.
    """

    import numpy as np

    required_main = {
        "T2M",
        "PS",
        "WS10M",
        "humidity_ratio_kg_kg",
        "active_drying_command",
        "fan_volume_flow_total_m3_h",
    }

    required_zone = {
        "time_position",
        "air_inlet_temp_c",
        "air_outlet_temp_c",
        "air_inlet_humidity_ratio_g_kg",
        "air_outlet_humidity_ratio_g_kg",
    }

    required_env = {
        "assembly",
        "area_m2",
        "r_layers_m2_k_w",
    }

    missing_main = required_main - set(
        coupled_profile.columns
    )
    missing_zone = required_zone - set(
        zone_profile.columns
    )
    missing_env = required_env - set(
        envelope_assemblies_df.columns
    )

    if missing_main:
        raise ValueError(
            "Для п.21 у часовому профілі відсутні параметри: "
            + ", ".join(sorted(missing_main))
        )

    if missing_zone:
        raise ValueError(
            "Для п.21 у зональному профілі відсутні параметри: "
            + ", ".join(sorted(missing_zone))
        )

    if missing_env:
        raise ValueError(
            "Для п.21 у вузлах огородження відсутні параметри: "
            + ", ".join(sorted(missing_env))
        )

    if step_minutes <= 0:
        raise ValueError(
            "Крок моделювання має бути більшим за нуль."
        )

    gross_flow_area_m2 = float(
        geometry.get(
            "gross_flow_area_m2",
            0.0,
        )
    )

    inside_length_m = float(
        geometry.get(
            "flow_path_length_m",
            0.0,
        )
    )

    chamber_l = float(
        geometry.get(
            "chamber_length_m",
            0.0,
        )
    )
    chamber_w = float(
        geometry.get(
            "chamber_width_m",
            0.0,
        )
    )
    chamber_h = float(
        geometry.get(
            "chamber_height_m",
            0.0,
        )
    )

    outside_length_m = max(
        chamber_l,
        chamber_w,
        chamber_h,
    )

    if gross_flow_area_m2 <= 0:
        raise ValueError(
            "Не визначено додатний геометричний переріз камери."
        )

    if inside_length_m <= 0:
        raise ValueError(
            "Не визначено довжину внутрішнього шляху повітря."
        )

    if outside_length_m <= 0:
        raise ValueError(
            "Не визначено характерний зовнішній розмір камери."
        )

    env = envelope_assemblies_df.copy()

    for col in [
        "area_m2",
        "r_layers_m2_k_w",
    ]:
        env[col] = pd.to_numeric(
            env[col],
            errors="coerce",
        )

    invalid_env = (
        env["area_m2"].isna()
        | (env["area_m2"] <= 0)
        | env["r_layers_m2_k_w"].isna()
        | (env["r_layers_m2_k_w"] <= 0)
    )

    if invalid_env.any():
        bad = env.loc[
            invalid_env,
            "assembly",
        ].astype(str).tolist()

        raise ValueError(
            "Некоректні A або Rшарів для вузлів: "
            + ", ".join(bad)
        )

    # ---------------------------------------------------------
    # Representative internal air state from the zonal model.
    # ---------------------------------------------------------
    zones = zone_profile.copy()

    for col in [
        "air_inlet_temp_c",
        "air_outlet_temp_c",
        "air_inlet_humidity_ratio_g_kg",
        "air_outlet_humidity_ratio_g_kg",
    ]:
        zones[col] = pd.to_numeric(
            zones[col],
            errors="coerce",
        )

    zones["stage21_zone_mean_temp_c"] = (
        zones["air_inlet_temp_c"]
        + zones["air_outlet_temp_c"]
    ) / 2.0

    zones["stage21_zone_mean_w_kg_kg"] = (
        (
            zones["air_inlet_humidity_ratio_g_kg"]
            + zones["air_outlet_humidity_ratio_g_kg"]
        )
        / 2.0
        / 1000.0
    )

    chamber_temp_by_time = (
        zones
        .groupby(
            "time_position",
            sort=True,
        )["stage21_zone_mean_temp_c"]
        .mean()
    )

    chamber_w_by_time = (
        zones
        .groupby(
            "time_position",
            sort=True,
        )["stage21_zone_mean_w_kg_kg"]
        .mean()
    )

    result = coupled_profile.copy()
    result["time_position"] = range(len(result))

    result["heat_loss_chamber_temp_c"] = (
        result["time_position"].map(
            chamber_temp_by_time.to_dict()
        )
    )

    result["heat_loss_chamber_w_kg_kg"] = (
        result["time_position"].map(
            chamber_w_by_time.to_dict()
        )
    )

    result["heat_loss_ambient_temp_c"] = (
        pd.to_numeric(
            result["T2M"],
            errors="coerce",
        )
    )

    result["heat_loss_ambient_w_kg_kg"] = (
        pd.to_numeric(
            result["humidity_ratio_kg_kg"],
            errors="coerce",
        )
    )

    result["heat_loss_pressure_kpa"] = (
        pd.to_numeric(
            result["PS"],
            errors="coerce",
        )
    )

    result["heat_loss_ws10m_m_s"] = (
        pd.to_numeric(
            result["WS10M"],
            errors="coerce",
        )
    )

    fan_flow_m3_h = pd.to_numeric(
        result["fan_volume_flow_total_m3_h"],
        errors="coerce",
    )

    result["heat_loss_inside_bulk_velocity_m_s"] = (
        fan_flow_m3_h
        / 3600.0
        / gross_flow_area_m2
    )

    active = (
        result["active_drying_command"]
        .fillna(False)
        .astype(bool)
    )

    # ---------------------------------------------------------
    # h_in(t)
    # ---------------------------------------------------------
    inside_conv = (
        flat_plate_forced_convection_stage21(
            velocity_m_s=(
                result[
                    "heat_loss_inside_bulk_velocity_m_s"
                ]
            ),
            characteristic_length_m=inside_length_m,
            temperature_c=(
                result["heat_loss_chamber_temp_c"]
            ),
            humidity_ratio_kg_kg=(
                result["heat_loss_chamber_w_kg_kg"]
            ),
            pressure_kpa=(
                result["heat_loss_pressure_kpa"]
            ),
        )
    )

    result["h_inside_w_m2_k"] = (
        inside_conv["h_w_m2_k"]
    ).where(active)

    result["re_inside"] = (
        inside_conv["reynolds"]
    ).where(active)

    result["nu_inside"] = (
        inside_conv["nusselt"]
    ).where(active)

    result["inside_flow_regime"] = (
        inside_conv["flow_regime"]
    ).where(active, "неактивний режим")

    # ---------------------------------------------------------
    # h_out(t), based directly on WS10M.
    # ---------------------------------------------------------
    outside_conv = (
        flat_plate_forced_convection_stage21(
            velocity_m_s=result[
                "heat_loss_ws10m_m_s"
            ],
            characteristic_length_m=outside_length_m,
            temperature_c=(
                result["heat_loss_ambient_temp_c"]
            ),
            humidity_ratio_kg_kg=(
                result["heat_loss_ambient_w_kg_kg"]
            ),
            pressure_kpa=(
                result["heat_loss_pressure_kpa"]
            ),
        )
    )

    result["h_outside_w_m2_k"] = (
        outside_conv["h_w_m2_k"]
    )

    result["re_outside"] = (
        outside_conv["reynolds"]
    )

    result["nu_outside"] = (
        outside_conv["nusselt"]
    )

    result["outside_flow_regime"] = (
        outside_conv["flow_regime"]
    )

    result["heat_loss_delta_t_c"] = (
        result["heat_loss_chamber_temp_c"]
        - result["heat_loss_ambient_temp_c"]
    )

    # ---------------------------------------------------------
    # Time-dependent U and UA for every assembly.
    # ---------------------------------------------------------
    ua_total = pd.Series(
        0.0,
        index=result.index,
        dtype="float64",
    )

    assembly_records = []

    for _, row_env in env.iterrows():
        assembly_name = str(
            row_env["assembly"]
        )
        area_m2 = float(
            row_env["area_m2"]
        )
        r_layers = float(
            row_env["r_layers_m2_k_w"]
        )

        r_inside = (
            1.0 / result["h_inside_w_m2_k"]
        )

        r_outside = (
            1.0 / result["h_outside_w_m2_k"]
        )

        r_total = (
            r_inside
            + r_layers
            + r_outside
        )

        u_t = 1.0 / r_total
        ua_t = u_t * area_m2

        ua_total = ua_total.add(
            ua_t.fillna(0.0),
            fill_value=0.0,
        )

        valid_u = (
            active
            & u_t.notna()
            & (u_t > 0)
        )

        assembly_records.append(
            {
                "assembly": assembly_name,
                "area_m2": area_m2,
                "r_layers_m2_k_w": r_layers,
                "mean_h_inside_w_m2_k": (
                    float(
                        result.loc[
                            valid_u,
                            "h_inside_w_m2_k",
                        ].mean()
                    )
                    if valid_u.any()
                    else float("nan")
                ),
                "mean_h_outside_w_m2_k": (
                    float(
                        result.loc[
                            valid_u,
                            "h_outside_w_m2_k",
                        ].mean()
                    )
                    if valid_u.any()
                    else float("nan")
                ),
                "mean_r_inside_m2_k_w": (
                    float(
                        (
                            1.0
                            / result.loc[
                                valid_u,
                                "h_inside_w_m2_k",
                            ]
                        ).mean()
                    )
                    if valid_u.any()
                    else float("nan")
                ),
                "mean_r_outside_m2_k_w": (
                    float(
                        (
                            1.0
                            / result.loc[
                                valid_u,
                                "h_outside_w_m2_k",
                            ]
                        ).mean()
                    )
                    if valid_u.any()
                    else float("nan")
                ),
                "mean_u_w_m2_k": (
                    float(
                        u_t.loc[
                            valid_u
                        ].mean()
                    )
                    if valid_u.any()
                    else float("nan")
                ),
                "min_u_w_m2_k": (
                    float(
                        u_t.loc[
                            valid_u
                        ].min()
                    )
                    if valid_u.any()
                    else float("nan")
                ),
                "max_u_w_m2_k": (
                    float(
                        u_t.loc[
                            valid_u
                        ].max()
                    )
                    if valid_u.any()
                    else float("nan")
                ),
            }
        )

    result["heat_loss_ua_total_w_k"] = (
        ua_total.where(active)
    )

    valid_h = (
        active
        & result["h_inside_w_m2_k"].notna()
        & (result["h_inside_w_m2_k"] > 0)
        & result["h_outside_w_m2_k"].notna()
        & (result["h_outside_w_m2_k"] > 0)
    )

    result["heat_loss_calculation_valid"] = (
        valid_h
    )

    positive_delta_t = (
        result["heat_loss_delta_t_c"]
        .clip(lower=0.0)
    )

    result["heat_loss_power_kw"] = (
        result["heat_loss_ua_total_w_k"]
        * positive_delta_t
        / 1000.0
    ).where(
        valid_h,
        float("nan"),
    )

    # Inactive intervals are not part of active drying heat loss.
    result.loc[
        ~active,
        "heat_loss_power_kw",
    ] = 0.0

    result["heat_gain_equivalent_kw"] = (
        result["heat_loss_ua_total_w_k"]
        * (
            -result["heat_loss_delta_t_c"]
        ).clip(lower=0.0)
        / 1000.0
    ).where(
        valid_h,
        float("nan"),
    )

    result.loc[
        ~active,
        "heat_gain_equivalent_kw",
    ] = 0.0

    dt_h = float(step_minutes) / 60.0

    result["heat_loss_energy_kwh_interval"] = (
        result["heat_loss_power_kw"]
        * dt_h
    )

    result["heat_loss_energy_kwh_cumulative"] = (
        result[
            "heat_loss_energy_kwh_interval"
        ]
        .fillna(0.0)
        .cumsum()
    )

    active_count = int(active.sum())
    valid_active_count = int(
        (active & valid_h).sum()
    )

    missing_active_count = (
        active_count - valid_active_count
    )

    if missing_active_count > 0:
        total_heat_loss_kwh = float("nan")
    else:
        total_heat_loss_kwh = float(
            result[
                "heat_loss_energy_kwh_interval"
            ].sum()
        )

    positive_losses = result.loc[
        active
        & valid_h
        & (
            result["heat_loss_power_kw"] > 0
        )
    ]

    peak_heat_loss_kw = (
        float(
            positive_losses[
                "heat_loss_power_kw"
            ].max()
        )
        if not positive_losses.empty
        else 0.0
    )

    mean_heat_loss_kw = (
        float(
            positive_losses[
                "heat_loss_power_kw"
            ].mean()
        )
        if not positive_losses.empty
        else 0.0
    )

    mean_delta_t_c = (
        float(
            positive_losses[
                "heat_loss_delta_t_c"
            ].mean()
        )
        if not positive_losses.empty
        else 0.0
    )

    mean_h_inside = (
        float(
            result.loc[
                active & valid_h,
                "h_inside_w_m2_k",
            ].mean()
        )
        if valid_active_count > 0
        else float("nan")
    )

    mean_h_outside = (
        float(
            result.loc[
                active & valid_h,
                "h_outside_w_m2_k",
            ].mean()
        )
        if valid_active_count > 0
        else float("nan")
    )

    mean_ua = (
        float(
            result.loc[
                active & valid_h,
                "heat_loss_ua_total_w_k",
            ].mean()
        )
        if valid_active_count > 0
        else float("nan")
    )

    total_area = float(
        env["area_m2"].sum()
    )

    mean_u_area_weighted = (
        mean_ua / total_area
        if (
            total_area > 0
            and pd.notna(mean_ua)
        )
        else float("nan")
    )

    summary = {
        "active_interval_count": active_count,
        "valid_active_interval_count": valid_active_count,
        "missing_active_interval_count": missing_active_count,
        "inside_characteristic_length_m": inside_length_m,
        "outside_characteristic_length_m": outside_length_m,
        "gross_flow_area_m2": gross_flow_area_m2,
        "mean_h_inside_w_m2_k": mean_h_inside,
        "mean_h_outside_w_m2_k": mean_h_outside,
        "mean_re_inside": (
            float(
                result.loc[
                    active & valid_h,
                    "re_inside",
                ].mean()
            )
            if valid_active_count > 0
            else float("nan")
        ),
        "mean_re_outside": (
            float(
                result.loc[
                    active & valid_h,
                    "re_outside",
                ].mean()
            )
            if valid_active_count > 0
            else float("nan")
        ),
        "mean_nu_inside": (
            float(
                result.loc[
                    active & valid_h,
                    "nu_inside",
                ].mean()
            )
            if valid_active_count > 0
            else float("nan")
        ),
        "mean_nu_outside": (
            float(
                result.loc[
                    active & valid_h,
                    "nu_outside",
                ].mean()
            )
            if valid_active_count > 0
            else float("nan")
        ),
        "mean_ua_w_k": mean_ua,
        "mean_area_weighted_u_w_m2_k": (
            mean_u_area_weighted
        ),
        "total_transmission_heat_loss_kwh": (
            total_heat_loss_kwh
        ),
        "peak_transmission_heat_loss_kw": (
            peak_heat_loss_kw
        ),
        "mean_transmission_heat_loss_kw": (
            mean_heat_loss_kw
        ),
        "mean_loss_delta_t_c": (
            mean_delta_t_c
        ),
        "external_wind_source": (
            "NASA POWER WS10M, 10 м, без корекції за висотою"
        ),
        "convection_model": (
            "середня примусова конвекція при обтіканні плоскої поверхні"
        ),
    }

    return (
        result,
        pd.DataFrame(assembly_records),
        summary,
    )


def calculate_recuperation_potential_stage22(
    coupled_profile: pd.DataFrame,
    step_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int | str]]:
    """
    Пункт 22. Теоретичний потенціал рекуперації теплоти
    відпрацьованого сушильного агента.

    На цьому етапі НЕ задається ефективність конкретного
    рекуператора, оскільки його тип і конструкція ще не вибрані.

    Гарячий потік:
        T_h,in = температура повітря після сушильної камери
        w_h    = вологовміст повітря після камери

    Холодний потік:
        T_c,in = температура зовнішнього повітря
        w_c    = зовнішній вологовміст

    Для обох потоків використовується одна і та сама витрата
    сухого повітря, що відповідає поточному повітрообміну сушарки.

    Теплоємнісні витрати:
        C_h = m_dot_da * (1.006 + 1.86*w_h)
        C_c = m_dot_da * (1.006 + 1.86*w_c)

    Теоретично максимальна потужність відчутної рекуперації:
        Qdot_max = C_min * max(T_h,in - T_c,in, 0)

    Для довільної ефективності epsilon:
        Qdot_rec = epsilon * Qdot_max

        T_c,out = T_c,in + Qdot_rec / C_c
        T_h,out = T_h,in - Qdot_rec / C_h

    Оскільки epsilon конкретного апарата ще невідома, програма
    формує параметричну таблицю для epsilon=0...1, а не підставляє
    довільне проєктне значення.

    Додатково виконується лише діагностична перевірка:
        T_h,out <= T_dp,h
    тобто чи опустилась би середня температура гарячого потоку
    нижче його точки роси. Це НЕ гарантує відсутності конденсації
    на поверхні теплообмінника, бо для цього потрібна локальна
    температура стінки та геометрія рекуператора.
    """
    import numpy as np

    required = {
        "T2M",
        "PS",
        "humidity_ratio_kg_kg",
        "drying_air_temperature_c",
        "dry_air_mass_flow_total_kg_h",
        "active_drying_command",
        "zonal_air_outlet_temp_c",
        "zonal_air_outlet_humidity_ratio_kg_kg",
    }

    missing = required - set(coupled_profile.columns)
    if missing:
        raise ValueError(
            "Для п.22 відсутні параметри: "
            + ", ".join(sorted(missing))
        )

    if step_minutes <= 0:
        raise ValueError(
            "Крок моделювання має бути більшим за нуль."
        )

    result = coupled_profile.copy()

    t_hot = pd.to_numeric(
        result["zonal_air_outlet_temp_c"],
        errors="coerce",
    )

    w_hot = pd.to_numeric(
        result["zonal_air_outlet_humidity_ratio_kg_kg"],
        errors="coerce",
    )

    t_cold = pd.to_numeric(
        result["T2M"],
        errors="coerce",
    )

    w_cold = pd.to_numeric(
        result["humidity_ratio_kg_kg"],
        errors="coerce",
    )

    t_target = pd.to_numeric(
        result["drying_air_temperature_c"],
        errors="coerce",
    )

    pressure_kpa = pd.to_numeric(
        result["PS"],
        errors="coerce",
    )

    mdot_da_kg_h = pd.to_numeric(
        result["dry_air_mass_flow_total_kg_h"],
        errors="coerce",
    )

    mdot_da_kg_s = (
        mdot_da_kg_h / 3600.0
    )

    active = (
        result["active_drying_command"]
        .fillna(False)
        .astype(bool)
    )

    cp_hot_kj_kg_da_k = (
        1.006 + 1.86 * w_hot
    )

    cp_cold_kj_kg_da_k = (
        1.006 + 1.86 * w_cold
    )

    c_hot_kw_k = (
        mdot_da_kg_s
        * cp_hot_kj_kg_da_k
    )

    c_cold_kw_k = (
        mdot_da_kg_s
        * cp_cold_kj_kg_da_k
    )

    c_min_kw_k = pd.concat(
        [
            c_hot_kw_k.rename("hot"),
            c_cold_kw_k.rename("cold"),
        ],
        axis=1,
    ).min(axis=1)

    c_max_kw_k = pd.concat(
        [
            c_hot_kw_k.rename("hot"),
            c_cold_kw_k.rename("cold"),
        ],
        axis=1,
    ).max(axis=1)

    capacity_ratio = (
        c_min_kw_k / c_max_kw_k
    ).where(
        c_max_kw_k > 0
    )

    delta_t_in_c = (
        t_hot - t_cold
    )

    qmax_kw = (
        c_min_kw_k
        * delta_t_in_c.clip(lower=0.0)
    ).where(
        active,
        0.0,
    )

    # Baseline теплота на нагріванняing demand of fresh air to target.
    q_baseline_kw = (
        c_cold_kw_k
        * (t_target - t_cold).clip(lower=0.0)
    ).where(
        active,
        0.0,
    )

    # Hot-stream dew point from humidity ratio and total pressure.
    p_v_hot_kpa = (
        w_hot
        * pressure_kpa
        / (0.621945 + w_hot)
    )

    gamma_hot = np.log(
        p_v_hot_kpa / 0.61094
    )

    t_dp_hot_c = (
        243.04
        * gamma_hot
        / (17.625 - gamma_hot)
    )

    # Effectiveness at which the bulk hot outlet would just reach
    # the inlet hot-stream dew point.
    q_bulk_dew_limit_kw = (
        c_hot_kw_k
        * (t_hot - t_dp_hot_c).clip(lower=0.0)
    )

    epsilon_bulk_dew_limit = (
        q_bulk_dew_limit_kw / qmax_kw
    ).where(
        qmax_kw > 0
    )

    epsilon_bulk_dew_limit = (
        epsilon_bulk_dew_limit
        .clip(lower=0.0, upper=1.0)
    )

    dt_h = float(step_minutes) / 60.0

    result["recup_hot_in_temp_c"] = t_hot
    result["recup_hot_in_w_kg_kg"] = w_hot
    result["recup_hot_in_dew_point_c"] = t_dp_hot_c

    result["recup_cold_in_temp_c"] = t_cold
    result["recup_cold_in_w_kg_kg"] = w_cold

    result["recup_c_hot_kw_k"] = c_hot_kw_k
    result["recup_c_cold_kw_k"] = c_cold_kw_k
    result["recup_c_min_kw_k"] = c_min_kw_k
    result["recup_capacity_ratio"] = capacity_ratio

    result["recup_delta_t_in_c"] = delta_t_in_c
    result["recup_qmax_sensible_kw"] = qmax_kw
    result["recup_baseline_air_heating_kw"] = q_baseline_kw

    result["recup_bulk_dew_epsilon_limit"] = (
        epsilon_bulk_dew_limit
    )

    result["recup_qmax_energy_kwh_interval"] = (
        qmax_kw * dt_h
    )

    result["recup_qmax_energy_kwh_cumulative"] = (
        result[
            "recup_qmax_energy_kwh_interval"
        ].cumsum()
    )

    # ---------------------------------------------------------
    # Parametric effectiveness table. No arbitrary design value.
    # ---------------------------------------------------------
    epsilon_values = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    ]

    scenario_rows = []

    active_recovery = (
        active
        & qmax_kw.notna()
        & (qmax_kw > 0)
        & (c_hot_kw_k > 0)
        & (c_cold_kw_k > 0)
    )

    baseline_energy_kwh = float(
        (q_baseline_kw * dt_h).sum()
    )

    qmax_energy_kwh = float(
        (
            result[
                "recup_qmax_energy_kwh_interval"
            ]
        ).sum()
    )

    for epsilon in epsilon_values:
        q_rec_kw = (
            float(epsilon) * qmax_kw
        )

        t_cold_out = (
            t_cold
            + q_rec_kw / c_cold_kw_k
        )

        t_hot_out = (
            t_hot
            - q_rec_kw / c_hot_kw_k
        )

        residual_heating_kw = (
            c_cold_kw_k
            * (
                t_target
                - t_cold_out
            ).clip(lower=0.0)
        ).where(
            active,
            0.0,
        )

        condensation_diag = (
            active_recovery
            & t_hot_out.notna()
            & t_dp_hot_c.notna()
            & (
                t_hot_out
                <= t_dp_hot_c
            )
        )

        recovered_energy_kwh = float(
            (q_rec_kw * dt_h).sum()
        )

        residual_energy_kwh = float(
            (
                residual_heating_kw
                * dt_h
            ).sum()
        )

        scenario_rows.append(
            {
                "effectiveness": float(epsilon),
                "recovered_energy_kwh": (
                    recovered_energy_kwh
                ),
                "residual_air_heating_kwh": (
                    residual_energy_kwh
                ),
                "air_heating_reduction_pct": (
                    (
                        1.0
                        - residual_energy_kwh
                        / baseline_energy_kwh
                    )
                    * 100.0
                    if baseline_energy_kwh > 0
                    else float("nan")
                ),
                "mean_cold_outlet_temp_c": (
                    float(
                        t_cold_out.loc[
                            active_recovery
                        ].mean()
                    )
                    if active_recovery.any()
                    else float("nan")
                ),
                "mean_hot_outlet_temp_c": (
                    float(
                        t_hot_out.loc[
                            active_recovery
                        ].mean()
                    )
                    if active_recovery.any()
                    else float("nan")
                ),
                "bulk_dewpoint_risk_intervals": int(
                    condensation_diag.sum()
                ),
            }
        )

    scenarios = pd.DataFrame(
        scenario_rows
    )

    valid_eps_limit = (
        epsilon_bulk_dew_limit.loc[
            active_recovery
        ]
        .dropna()
    )

    minimum_bulk_dew_limit = (
        float(valid_eps_limit.min())
        if not valid_eps_limit.empty
        else float("nan")
    )

    mean_hot_in_temp = (
        float(
            t_hot.loc[
                active_recovery
            ].mean()
        )
        if active_recovery.any()
        else float("nan")
    )

    mean_cold_in_temp = (
        float(
            t_cold.loc[
                active_recovery
            ].mean()
        )
        if active_recovery.any()
        else float("nan")
    )

    mean_hot_dp = (
        float(
            t_dp_hot_c.loc[
                active_recovery
            ].mean()
        )
        if active_recovery.any()
        else float("nan")
    )

    peak_qmax_kw = (
        float(
            qmax_kw.loc[
                active_recovery
            ].max()
        )
        if active_recovery.any()
        else 0.0
    )

    mean_qmax_kw = (
        float(
            qmax_kw.loc[
                active_recovery
            ].mean()
        )
        if active_recovery.any()
        else 0.0
    )

    summary = {
        "active_recovery_interval_count": int(
            active_recovery.sum()
        ),
        "mean_hot_inlet_temp_c": (
            mean_hot_in_temp
        ),
        "mean_cold_inlet_temp_c": (
            mean_cold_in_temp
        ),
        "mean_hot_inlet_dew_point_c": (
            mean_hot_dp
        ),
        "peak_qmax_sensible_kw": (
            peak_qmax_kw
        ),
        "mean_qmax_sensible_kw": (
            mean_qmax_kw
        ),
        "qmax_sensible_energy_kwh": (
            qmax_energy_kwh
        ),
        "baseline_air_heating_energy_kwh": (
            baseline_energy_kwh
        ),
        "maximum_theoretical_heating_offset_pct": (
            (
                qmax_energy_kwh
                / baseline_energy_kwh
                * 100.0
            )
            if baseline_energy_kwh > 0
            else float("nan")
        ),
        "minimum_bulk_dewpoint_effectiveness_limit": (
            minimum_bulk_dew_limit
        ),
        "model_type": (
            "сухий відчутний повітря-повітря рекуператор; "
            "параметричний аналіз ефективності"
        ),
    }

    return result, scenarios, summary




def calculate_unified_heat_balance_stage23(
    air_heating_profile: pd.DataFrame,
    heat_loss_profile: pd.DataFrame,
    recuperation_profile: pd.DataFrame,
    product_summary: dict | None,
    evaporation_summary: dict | None,
    construction_summary: dict | None,
    step_minutes: int,
) -> tuple[
    pd.DataFrame,
    pd.DataFrame,
    pd.DataFrame,
    dict[str, float | int | str],
]:
    """
    Пункт 23. Зведений нестаціонарний тепловий баланс.

    Мета цього етапу — об'єднати ТІЛЬКИ ті складові, які вже
    розраховані без подвійного обліку.

    Динамічно визначені складові:
        Qdot_air(t)   — нагрівання свіжого сушильного агента, п.17;
        Qdot_rec(t)   — повернена відчутна теплота, п.22;
        Qdot_loss(t)  — трансмісійні втрати через огородження, п.21.

    Для заданого сценарію ефективності рекуператора epsilon:
        Qdot_air,after_rec(t) =
            max[Qdot_air(t) - epsilon*Qdot_max_rec(t), 0]

        Qdot_known(t) =
            Qdot_air,after_rec(t) + Qdot_loss(t)

    ВАЖЛИВО ПРО ВИПАРОВУВАННЯ:
    у зональній моделі п.15 повітря проходить через зерно
    приблизно по лінії сталої ентальпії:
        h_air,out ≈ h_air,in
    а додана водяна пара супроводжується охолодженням повітря.
    Тому Q_evap з п.18 є діагностичною енергетичною
    характеристикою фазового переходу і НЕ додається вдруге
    до зовнішнього теплового навантаження.

    НАГРІВАННЯ ПРОДУКТУ:
    п.19 поки дає лише інтегральну проєктну оцінку Q_product,
    але не Qdot_product(t). Тому її можна показати в балансі
    циклу, але не можна довільно розподіляти по часових кроках.

    КОНСТРУКЦІЇ:
    п.20 дає C_constr = sum(m_i*c_p,i), але без T_constr(t)
    неможливо визначити:
        Qdot_constr(t) = C_constr * dT_constr/dt
    Тому теплота накопичення конструкцією тут НЕ вигадується
    і залишається незамкненим членом балансу.

    Таким чином цей етап формує:
      1) коректний динамічний баланс уже визначених складових;
      2) енергетичний реєстр складових, які не слід додавати двічі;
      3) перелік ще невизначених членів до повного замикання балансу.
    """
    import numpy as np

    if step_minutes <= 0:
        raise ValueError(
            "Крок моделювання має бути більшим за нуль."
        )

    n_air = len(air_heating_profile)
    n_loss = len(heat_loss_profile)
    n_rec = len(recuperation_profile)

    if not (
        n_air == n_loss == n_rec
    ):
        raise ValueError(
            "Часові профілі п.17, п.21 і п.22 мають різну довжину."
        )

    required_air = {
        "air_heating_power_kw",
        "active_drying_command",
        "dry_air_mass_flow_total_kg_h",
        "zonal_air_inlet_temp_c",
        "zonal_air_inlet_humidity_ratio_kg_kg",
        "zonal_air_outlet_temp_c",
        "zonal_air_outlet_humidity_ratio_kg_kg",
    }

    required_loss = {
        "heat_loss_power_kw",
    }

    required_rec = {
        "recup_qmax_sensible_kw",
        "recup_baseline_air_heating_kw",
    }

    missing_air = required_air - set(
        air_heating_profile.columns
    )
    missing_loss = required_loss - set(
        heat_loss_profile.columns
    )
    missing_rec = required_rec - set(
        recuperation_profile.columns
    )

    if missing_air:
        raise ValueError(
            "Для п.23 у профілі п.17 відсутні: "
            + ", ".join(sorted(missing_air))
        )

    if missing_loss:
        raise ValueError(
            "Для п.23 у профілі п.21 відсутні: "
            + ", ".join(sorted(missing_loss))
        )

    if missing_rec:
        raise ValueError(
            "Для п.23 у профілі п.22 відсутні: "
            + ", ".join(sorted(missing_rec))
        )

    result = air_heating_profile.copy()

    q_air_kw = pd.to_numeric(
        air_heating_profile[
            "air_heating_power_kw"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    q_loss_kw = pd.to_numeric(
        heat_loss_profile[
            "heat_loss_power_kw"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    q_rec_max_kw = pd.to_numeric(
        recuperation_profile[
            "recup_qmax_sensible_kw"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    q_rec_baseline_kw = pd.to_numeric(
        recuperation_profile[
            "recup_baseline_air_heating_kw"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    active = (
        air_heating_profile[
            "active_drying_command"
        ]
        .fillna(False)
        .astype(bool)
        .reset_index(drop=True)
    )

    # A missing transmission-loss result in an active interval means
    # the dynamic balance is not closed for that interval.
    invalid_loss = (
        active
        & q_loss_kw.isna()
    )

    if invalid_loss.any():
        raise ValueError(
            "П.21 не має валідного значення теплових втрат "
            f"для {int(invalid_loss.sum())} активних інтервалів."
        )

    q_loss_kw = q_loss_kw.fillna(0.0)

    q_air_kw = q_air_kw.fillna(0.0)
    q_rec_max_kw = q_rec_max_kw.fillna(0.0)
    q_rec_baseline_kw = (
        q_rec_baseline_kw.fillna(0.0)
    )

    dt_h = float(step_minutes) / 60.0

    # ---------------------------------------------------------
    # Cross-check 1:
    # Stage-22 baseline fresh-air heating should reproduce stage 17.
    # ---------------------------------------------------------
    baseline_check_kw = (
        q_air_kw
        - q_rec_baseline_kw
    )

    max_baseline_check_error_kw = float(
        baseline_check_kw.abs().max()
    )

    # ---------------------------------------------------------
    # Cross-check 2:
    # Stage-15 chamber air is treated along constant enthalpy.
    # This is the key reason why stage-18 evaporation energy must
    # not be added again as an external heat-demand term.
    # ---------------------------------------------------------
    t_in = pd.to_numeric(
        air_heating_profile[
            "zonal_air_inlet_temp_c"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    w_in = pd.to_numeric(
        air_heating_profile[
            "zonal_air_inlet_humidity_ratio_kg_kg"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    t_out = pd.to_numeric(
        air_heating_profile[
            "zonal_air_outlet_temp_c"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    w_out = pd.to_numeric(
        air_heating_profile[
            "zonal_air_outlet_humidity_ratio_kg_kg"
        ],
        errors="coerce",
    ).reset_index(drop=True)

    mdot_da_kg_s = (
        pd.to_numeric(
            air_heating_profile[
                "dry_air_mass_flow_total_kg_h"
            ],
            errors="coerce",
        )
        .reset_index(drop=True)
        / 3600.0
    )

    h_in = moist_air_enthalpy_kj_kg_da(
        temperature_c=t_in,
        humidity_ratio_kg_kg=w_in,
    )
    h_in.index = result.index

    h_out = moist_air_enthalpy_kj_kg_da(
        temperature_c=t_out,
        humidity_ratio_kg_kg=w_out,
    )
    h_out.index = result.index

    chamber_air_enthalpy_delta_kw = (
        mdot_da_kg_s.to_numpy()
        * (
            h_out.to_numpy()
            - h_in.to_numpy()
        )
    )

    chamber_air_enthalpy_delta_kw = pd.Series(
        chamber_air_enthalpy_delta_kw,
        index=result.index,
        dtype="float64",
    )

    chamber_air_enthalpy_delta_kw = (
        chamber_air_enthalpy_delta_kw.where(
            active.to_numpy(),
            0.0,
        )
    )

    max_chamber_enthalpy_balance_error_kw = float(
        chamber_air_enthalpy_delta_kw
        .abs()
        .max()
    )

    # Store base diagnostic columns.
    result["balance_air_heating_no_rec_kw"] = (
        q_air_kw.to_numpy()
    )

    result["balance_transmission_loss_kw"] = (
        q_loss_kw.to_numpy()
    )

    result["balance_recuperation_qmax_kw"] = (
        q_rec_max_kw.to_numpy()
    )

    result[
        "balance_stage17_vs_stage22_check_kw"
    ] = baseline_check_kw.to_numpy()

    result[
        "balance_chamber_air_enthalpy_delta_kw"
    ] = chamber_air_enthalpy_delta_kw.to_numpy()

    # ---------------------------------------------------------
    # Parametric balance versus recuperator effectiveness.
    # No arbitrary design epsilon is selected.
    # ---------------------------------------------------------
    epsilon_values = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    ]

    product_design_kwh = (
        float(
            product_summary[
                "total_initial_product_sensible_heat_kwh"
            ]
        )
        if (
            product_summary is not None
            and "total_initial_product_sensible_heat_kwh"
            in product_summary
        )
        else float("nan")
    )

    evaporation_diag_kwh = (
        float(
            evaporation_summary[
                "total_evaporation_energy_kwh"
            ]
        )
        if (
            evaporation_summary is not None
            and "total_evaporation_energy_kwh"
            in evaporation_summary
        )
        else float("nan")
    )

    construction_capacity_kj_k = (
        float(
            construction_summary[
                "total_thermal_capacity_kj_k"
            ]
        )
        if (
            construction_summary is not None
            and "total_thermal_capacity_kj_k"
            in construction_summary
        )
        else float("nan")
    )

    q_air_no_rec_energy_kwh = float(
        (q_air_kw * dt_h).sum()
    )

    q_loss_energy_kwh = float(
        (q_loss_kw * dt_h).sum()
    )

    scenario_rows = []

    profile_eps_columns = {}

    for epsilon in epsilon_values:
        q_rec_kw = (
            float(epsilon)
            * q_rec_max_kw
        )

        # Recovery cannot reduce the external fresh-air heating below zero.
        q_air_after_rec_kw = (
            q_air_kw - q_rec_kw
        ).clip(lower=0.0)

        q_known_kw = (
            q_air_after_rec_kw
            + q_loss_kw
        )

        e_rec_kwh = float(
            (q_rec_kw * dt_h).sum()
        )

        e_air_after_rec_kwh = float(
            (
                q_air_after_rec_kw
                * dt_h
            ).sum()
        )

        e_known_dynamic_kwh = float(
            (
                q_known_kw
                * dt_h
            ).sum()
        )

        e_with_product_design_kwh = (
            e_known_dynamic_kwh
            + product_design_kwh
            if pd.notna(product_design_kwh)
            else float("nan")
        )

        scenario_rows.append(
            {
                "effectiveness": float(epsilon),
                "recovered_sensible_energy_kwh": (
                    e_rec_kwh
                ),
                "fresh_air_heating_after_rec_kwh": (
                    e_air_after_rec_kwh
                ),
                "transmission_loss_kwh": (
                    q_loss_energy_kwh
                ),
                "known_dynamic_source_energy_kwh": (
                    e_known_dynamic_kwh
                ),
                "product_design_heat_kwh": (
                    product_design_kwh
                ),
                "known_cycle_energy_plus_product_kwh": (
                    e_with_product_design_kwh
                ),
                "construction_storage_status": (
                    "не визначено без Tконстр(t)"
                ),
                "source_reduction_vs_no_rec_pct": (
                    (
                        1.0
                        - e_known_dynamic_kwh
                        / (
                            q_air_no_rec_energy_kwh
                            + q_loss_energy_kwh
                        )
                    )
                    * 100.0
                    if (
                        q_air_no_rec_energy_kwh
                        + q_loss_energy_kwh
                    ) > 0
                    else float("nan")
                ),
            }
        )

        # Keep three illustrative time profiles only.
        if epsilon in {
            0.0,
            0.5,
            1.0,
        }:
            profile_eps_columns[
                f"balance_known_power_eps_{int(epsilon*100)}_kw"
            ] = q_known_kw.to_numpy()

    for col, values in profile_eps_columns.items():
        result[col] = values

    scenarios = pd.DataFrame(
        scenario_rows
    )

    # ---------------------------------------------------------
    # Energy ledger: explicitly states what is added and what is not.
    # ---------------------------------------------------------
    ledger_rows = [
        {
            "component": (
                "Нагрівання свіжого сушильного агента, п.17"
            ),
            "role": (
                "Додається до зовнішньої теплової потреби "
                "до врахування рекуперації"
            ),
            "energy_kwh": (
                q_air_no_rec_energy_kwh
            ),
            "time_resolved": "так",
        },
        {
            "component": (
                "Рекуперація відпрацьованого повітря, п.22"
            ),
            "role": (
                "Віднімається; залежить від εрек"
            ),
            "energy_kwh": float("nan"),
            "time_resolved": "так",
        },
        {
            "component": (
                "Трансмісійні втрати через огородження, п.21"
            ),
            "role": (
                "Додаються до зовнішньої теплової потреби"
            ),
            "energy_kwh": (
                q_loss_energy_kwh
            ),
            "time_resolved": "так",
        },
        {
            "component": (
                "Теплота фазового переходу води, п.18"
            ),
            "role": (
                "НЕ додається окремо: використовується як "
                "діагностична характеристика, бо зональна модель "
                "п.15 уже переносить її через охолодження/зволоження "
                "повітря при майже сталій ентальпії"
            ),
            "energy_kwh": (
                evaporation_diag_kwh
            ),
            "time_resolved": "діагностично",
        },
        {
            "component": (
                "Нагрівання продукту, п.19"
            ),
            "role": (
                "Може бути додано лише на рівні енергії циклу; "
                "часовий профіль Q̇прод(t) ще не визначено"
            ),
            "energy_kwh": (
                product_design_kwh
            ),
            "time_resolved": "ні",
        },
        {
            "component": (
                "Акумулювання теплоти конструкцією, п.20"
            ),
            "role": (
                "Ще не додається: відоме Cконстр, але невідоме "
                "Tконстр(t)"
            ),
            "energy_kwh": float("nan"),
            "time_resolved": "ні",
        },
    ]

    ledger = pd.DataFrame(
        ledger_rows
    )

    # ---------------------------------------------------------
    # Summary.
    # ---------------------------------------------------------
    no_rec_dynamic_kwh = (
        q_air_no_rec_energy_kwh
        + q_loss_energy_kwh
    )

    eps50_row = scenarios.loc[
        scenarios["effectiveness"] == 0.5
    ].iloc[0]

    eps100_row = scenarios.loc[
        scenarios["effectiveness"] == 1.0
    ].iloc[0]

    summary = {
        "air_heating_no_rec_kwh": (
            q_air_no_rec_energy_kwh
        ),
        "transmission_loss_kwh": (
            q_loss_energy_kwh
        ),
        "known_dynamic_no_rec_kwh": (
            no_rec_dynamic_kwh
        ),
        "product_design_heat_kwh": (
            product_design_kwh
        ),
        "evaporation_diagnostic_kwh": (
            evaporation_diag_kwh
        ),
        "construction_capacity_kj_k": (
            construction_capacity_kj_k
        ),
        "known_dynamic_eps50_kwh": float(
            eps50_row[
                "known_dynamic_source_energy_kwh"
            ]
        ),
        "known_dynamic_eps100_kwh": float(
            eps100_row[
                "known_dynamic_source_energy_kwh"
            ]
        ),
        "max_stage17_stage22_baseline_error_kw": (
            max_baseline_check_error_kw
        ),
        "max_chamber_air_enthalpy_balance_error_kw": (
            max_chamber_enthalpy_balance_error_kw
        ),
        "balance_closure_status": (
            "частково замкнений: динамічно замкнені повітря, "
            "рекуперація та трансмісійні втрати; "
            "Q̇прод(t) і Q̇констр(t) ще не визначені"
        ),
    }

    return result, scenarios, ledger, summary





def calculate_product_temperature_stage24(
    coupled_profile: pd.DataFrame,
    geometry: dict,
    dry_matter_kg: float,
    initial_product_temp_c: float,
    dry_matter_cp_kj_kg_k: float,
    water_cp_kj_kg_k: float,
    step_minutes: int,
    equivalent_kernel_diameter_m: float = 0.00449,
    reference_kernel_density_kg_m3: float = 1351.4,
    max_product_temp_c: float | None = None,
) -> tuple[pd.DataFrame, dict[str, float | int | str]]:
    """Пункт 24A. Динамічна температура пшениці у нерухомому зерновому шарі."""
    import numpy as np

    required = {
        "active_drying_command",
        "zonal_air_inlet_temp_c",
        "zonal_air_outlet_temp_c",
        "zonal_air_inlet_humidity_ratio_kg_kg",
        "zonal_air_outlet_humidity_ratio_kg_kg",
        "PS",
        "air_velocity_m_s",
        "actual_water_removed_interval_kg",
        "zonal_average_x_start_db_kg_kg",
    }
    missing = required - set(coupled_profile.columns)
    if missing:
        raise ValueError("Для динаміки продукту в п.24 відсутні: " + ", ".join(sorted(missing)))
    if step_minutes <= 0:
        raise ValueError("Крок часу має бути більшим за нуль.")
    if dry_matter_kg <= 0:
        raise ValueError("Маса сухої речовини має бути більшою за нуль.")
    if equivalent_kernel_diameter_m <= 0:
        raise ValueError("Еквівалентний діаметр зернівки має бути > 0.")
    if reference_kernel_density_kg_m3 <= 0:
        raise ValueError("Густина зернівки має бути > 0.")

    bed_volume_m3 = float(geometry.get("product_layer_volume_m3", 0.0))
    bulk_density_kg_m3 = float(geometry.get("calculated_bulk_loading_kg_m3", 0.0))
    if bed_volume_m3 <= 0:
        raise ValueError("У геометрії не визначено додатний об'єм шару.")
    if bulk_density_kg_m3 <= 0:
        raise ValueError("У геометрії не визначено додатну насипну густину шару.")

    porosity = 1.0 - bulk_density_kg_m3 / float(reference_kernel_density_kg_m3)
    if not (0.0 < porosity < 1.0):
        raise ValueError(
            "Розрахована пористість шару вийшла поза фізичним діапазоном 0<ε<1. "
            "Перевірте геометрію шару та прийняту густину продукту."
        )

    result = coupled_profile.copy()
    n = len(result)
    active = result["active_drying_command"].fillna(False).astype(bool)

    t_air_mean = (
        pd.to_numeric(result["zonal_air_inlet_temp_c"], errors="coerce")
        + pd.to_numeric(result["zonal_air_outlet_temp_c"], errors="coerce")
    ) / 2.0
    w_air_mean = (
        pd.to_numeric(result["zonal_air_inlet_humidity_ratio_kg_kg"], errors="coerce")
        + pd.to_numeric(result["zonal_air_outlet_humidity_ratio_kg_kg"], errors="coerce")
    ) / 2.0
    pressure_kpa = pd.to_numeric(result["PS"], errors="coerce")
    superficial_velocity_m_s = pd.to_numeric(result["air_velocity_m_s"], errors="coerce")

    air_props = air_transport_properties_stage21(
        temperature_c=t_air_mean,
        humidity_ratio_kg_kg=w_air_mean,
        pressure_kpa=pressure_kpa,
    )

    re_p = (
        air_props["rho_kg_m3"] * superficial_velocity_m_s * float(equivalent_kernel_diameter_m)
        / air_props["mu_pa_s"]
    )
    nu_p = 2.0 + 1.1 * re_p.clip(lower=0.0) ** 0.6 * air_props["prandtl"] ** (1.0 / 3.0)
    h_p_w_m2_k = nu_p * air_props["k_w_m_k"] / float(equivalent_kernel_diameter_m)

    specific_interfacial_area_m2_m3 = 6.0 * (1.0 - porosity) / float(equivalent_kernel_diameter_m)
    effective_interfacial_area_m2 = specific_interfacial_area_m2_m3 * bed_volume_m3
    h_v_w_m3_k = h_p_w_m2_k * specific_interfacial_area_m2_m3
    ua_p_kw_k = h_v_w_m3_k * bed_volume_m3 / 1000.0

    dt_s = float(step_minutes) * 60.0
    dt_h = float(step_minutes) / 60.0
    t_old = float(initial_product_temp_c)

    temp_start=[]; temp_end=[]; cp_total_kj_k=[]; water_mass_kg=[]; latent_power_kw=[]
    convective_power_kw=[]; sensible_storage_power_kw=[]; balance_residual_kw=[]; hfg_kj_kg=[]

    for i in range(n):
        temp_start.append(t_old)
        x_start = pd.to_numeric(pd.Series([result.iloc[i]["zonal_average_x_start_db_kg_kg"]]), errors="coerce").iloc[0]
        if pd.isna(x_start):
            m_w = float("nan"); c_p_total = float("nan")
        else:
            m_w = float(dry_matter_kg) * float(x_start)
            c_p_total = float(dry_matter_kg)*float(dry_matter_cp_kj_kg_k) + m_w*float(water_cp_kj_kg_k)
        water_mass_kg.append(m_w); cp_total_kj_k.append(c_p_total)

        if (
            not bool(active.iloc[i]) or pd.isna(t_air_mean.iloc[i]) or pd.isna(ua_p_kw_k.iloc[i])
            or ua_p_kw_k.iloc[i] <= 0 or not pd.notna(c_p_total) or c_p_total <= 0
        ):
            t_new=t_old; q_lat=0.0; q_conv=0.0; q_sens=0.0; residual=0.0
            hfg=2501.0-2.326*float(t_old)
        else:
            removed_kg = float(max(0.0, pd.to_numeric(pd.Series([result.iloc[i]["actual_water_removed_interval_kg"]]), errors="coerce").fillna(0.0).iloc[0]))
            m_dot_evap_kg_s = removed_kg/dt_s
            hfg = 2501.0-2.326*float(t_old)
            q_lat = m_dot_evap_kg_s*hfg
            c_over_dt_kw_k = c_p_total/dt_s
            ua=float(ua_p_kw_k.iloc[i]); ta=float(t_air_mean.iloc[i])
            t_new=(c_over_dt_kw_k*t_old + ua*ta - q_lat)/(c_over_dt_kw_k+ua)
            q_conv=ua*(ta-t_new)
            q_sens=c_over_dt_kw_k*(t_new-t_old)
            residual=q_conv-q_lat-q_sens

        temp_end.append(t_new); latent_power_kw.append(q_lat); convective_power_kw.append(q_conv)
        sensible_storage_power_kw.append(q_sens); balance_residual_kw.append(residual); hfg_kj_kg.append(hfg)
        t_old=float(t_new)

    result["stage24_product_air_mean_temp_c"]=t_air_mean
    result["stage24_product_temp_start_c"]=temp_start
    result["stage24_product_temp_end_c"]=temp_end
    result["stage24_product_water_mass_kg"]=water_mass_kg
    result["stage24_product_heat_capacity_kj_k"]=cp_total_kj_k
    result["stage24_product_re"]=re_p
    result["stage24_product_nu"]=nu_p
    result["stage24_product_h_w_m2_k"]=h_p_w_m2_k
    result["stage24_product_hv_w_m3_k"]=h_v_w_m3_k
    result["stage24_product_ua_kw_k"]=ua_p_kw_k
    result["stage24_product_hfg_kj_kg"]=hfg_kj_kg
    result["stage24_product_latent_power_kw"]=latent_power_kw
    result["stage24_product_convective_power_kw"]=convective_power_kw
    result["stage24_product_sensible_storage_kw"]=sensible_storage_power_kw
    result["stage24_product_balance_residual_kw"]=balance_residual_kw
    result["stage24_product_sensible_energy_kwh_interval"] = result["stage24_product_sensible_storage_kw"]*dt_h
    result["stage24_product_sensible_energy_kwh_cumulative"] = result["stage24_product_sensible_energy_kwh_interval"].cumsum()

    active_mask = active & pd.Series(temp_end,index=result.index).notna()
    max_temp=float(pd.Series(temp_end,index=result.index).loc[active_mask].max()) if active_mask.any() else float("nan")
    final_temp=float(pd.Series(temp_end,index=result.index).loc[active_mask].iloc[-1]) if active_mask.any() else float(initial_product_temp_c)
    sensible_energy_kwh=float(result["stage24_product_sensible_energy_kwh_interval"].sum())
    max_balance_residual_kw=float(pd.Series(balance_residual_kw,dtype="float64").abs().max())
    max_temp_exceeded=bool(max_product_temp_c is not None and pd.notna(max_temp) and max_temp>float(max_product_temp_c))
    valid_re=re_p.loc[active & re_p.notna()]
    re_in_reference_range=bool(valid_re.empty or (float(valid_re.min())>=15.0 and float(valid_re.max())<=8500.0))

    summary={
        "initial_product_temp_c":float(initial_product_temp_c),
        "final_product_temp_c":final_temp,
        "max_product_temp_c_model":max_temp,
        "max_product_temp_limit_c":float(max_product_temp_c) if max_product_temp_c is not None else float("nan"),
        "max_product_temp_exceeded":max_temp_exceeded,
        "equivalent_kernel_diameter_mm":float(equivalent_kernel_diameter_m)*1000.0,
        "reference_kernel_density_kg_m3":float(reference_kernel_density_kg_m3),
        "bed_bulk_density_kg_m3":bulk_density_kg_m3,
        "bed_porosity":porosity,
        "reference_pionier_bulk_density_kg_m3":782.46,
        "reference_pionier_porosity":0.421,
        "bulk_density_difference_vs_pionier_pct":(bulk_density_kg_m3-782.46)/782.46*100.0,
        "bed_volume_m3":bed_volume_m3,
        "specific_interfacial_area_m2_m3":specific_interfacial_area_m2_m3,
        "effective_product_surface_area_m2":effective_interfacial_area_m2,
        "mean_product_h_w_m2_k":float(h_p_w_m2_k.loc[active].mean()) if active.any() else float("nan"),
        "mean_product_hv_w_m3_k":float(h_v_w_m3_k.loc[active].mean()) if active.any() else float("nan"),
        "mean_product_re":float(re_p.loc[active].mean()) if active.any() else float("nan"),
        "mean_product_nu":float(nu_p.loc[active].mean()) if active.any() else float("nan"),
        "re_in_reference_range":re_in_reference_range,
        "product_sensible_energy_kwh":sensible_energy_kwh,
        "max_product_energy_balance_residual_kw":max_balance_residual_kw,
        "coupling_status":"one-way теплова підмодель нерухомого зернового шару",
    }
    return result, summary



def simulate_multilayer_wall_stage24(
    construction_components: pd.DataFrame,
    heat_loss_profile: pd.DataFrame,
    initial_construction_temp_c: float,
    step_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | int | str]]:
    """Пункт 24B. Нестаціонарна RC-модель багатошарового огородження."""
    import numpy as np

    required_components={"include","element_role","assembly","component","area_m2","thickness_mm","thermal_conductivity_w_m_k","mass_kg","cp_kj_kg_k"}
    missing=required_components-set(construction_components.columns)
    if missing: raise ValueError("Для RC-моделі огородження відсутні: "+", ".join(sorted(missing)))
    required_profile={"active_drying_command","heat_loss_chamber_temp_c","heat_loss_ambient_temp_c","h_inside_w_m2_k","h_outside_w_m2_k"}
    missing_profile=required_profile-set(heat_loss_profile.columns)
    if missing_profile: raise ValueError("У профілі п.21 відсутні: "+", ".join(sorted(missing_profile)))
    if step_minutes<=0: raise ValueError("Крок часу має бути більшим за нуль.")

    layers=construction_components.copy()
    layers=layers.loc[layers["include"].fillna(False).astype(bool)&(layers["element_role"].astype(str)=="Шар огородження")].copy()
    if layers.empty: raise ValueError("У п.20 немає активних шарів огородження.")
    for col in ["area_m2","thickness_mm","thermal_conductivity_w_m_k","mass_kg","cp_kj_kg_k"]:
        layers[col]=pd.to_numeric(layers[col],errors="coerce")
    invalid=(layers[["area_m2","thickness_mm","thermal_conductivity_w_m_k","mass_kg","cp_kj_kg_k"]].isna().any(axis=1)
             |(layers["area_m2"]<=0)|(layers["thickness_mm"]<=0)|(layers["thermal_conductivity_w_m_k"]<=0)
             |(layers["mass_kg"]<=0)|(layers["cp_kj_kg_k"]<=0))
    if invalid.any():
        raise ValueError("Некоректні властивості шарів: "+", ".join(layers.loc[invalid,"component"].astype(str).tolist()))

    active=heat_loss_profile["active_drying_command"].fillna(False).astype(bool)
    dt_s=float(step_minutes)*60.0; dt_h=float(step_minutes)/60.0
    result=heat_loss_profile.copy()
    q_chamber_total_kw=pd.Series(0.0,index=result.index,dtype="float64")
    q_ambient_total_kw=pd.Series(0.0,index=result.index,dtype="float64")
    q_storage_total_kw=pd.Series(0.0,index=result.index,dtype="float64")
    residual_total_kw=pd.Series(0.0,index=result.index,dtype="float64")
    temp_weighted_numerator=pd.Series(0.0,index=result.index,dtype="float64")
    total_capacity_kj_k=0.0; node_records=[]

    for assembly_name,group in layers.groupby("assembly",sort=False):
        group=group.copy(); areas=group["area_m2"].to_numpy(dtype=float)
        if float(areas.max())-float(areas.min())>1e-6: raise ValueError(f"Вузол «{assembly_name}» має різні площі шарів.")
        area=float(areas[0]); delta_m=group["thickness_mm"].to_numpy(dtype=float)/1000.0
        lamb=group["thermal_conductivity_w_m_k"].to_numpy(dtype=float)
        c_j_k=group["mass_kg"].to_numpy(dtype=float)*group["cp_kj_kg_k"].to_numpy(dtype=float)*1000.0
        c_kj_k=c_j_k/1000.0; n_layers=len(group)
        t_nodes=np.full(n_layers,float(initial_construction_temp_c),dtype=float)
        total_capacity_kj_k+=float(c_kj_k.sum())
        r_between=[]
        for j in range(n_layers-1):
            r_between.append(delta_m[j]/(2*lamb[j]*area)+delta_m[j+1]/(2*lamb[j+1]*area))

        for i in range(len(result)):
            t_start=t_nodes.copy()
            t_amb=float(result.iloc[i]["heat_loss_ambient_temp_c"]); h_out=float(result.iloc[i]["h_outside_w_m2_k"])
            if not pd.notna(t_amb) or not pd.notna(h_out) or h_out<=0:
                raise ValueError("Для RC-моделі огородження відсутні Tзовн або hзовн у часовому ряді.")
            r_out=delta_m[-1]/(2*lamb[-1]*area)+1.0/(h_out*area); g_out=1.0/r_out
            is_active=bool(active.iloc[i])
            if is_active:
                h_in=float(result.iloc[i]["h_inside_w_m2_k"]); t_air=float(result.iloc[i]["heat_loss_chamber_temp_c"])
                if not pd.notna(h_in) or h_in<=0 or not pd.notna(t_air):
                    raise ValueError("Для активного інтервалу відсутні Tкам або hвн.")
                r_in=1.0/(h_in*area)+delta_m[0]/(2*lamb[0]*area); g_in=1.0/r_in
            else:
                t_air=float("nan"); g_in=0.0

            g_between=[1.0/r for r in r_between]
            matrix=np.zeros((n_layers,n_layers),dtype=float); rhs=np.zeros(n_layers,dtype=float)
            for j in range(n_layers):
                c_dt=c_j_k[j]/dt_s; matrix[j,j]+=c_dt; rhs[j]+=c_dt*t_nodes[j]
                if j==0:
                    if g_in>0: matrix[j,j]+=g_in; rhs[j]+=g_in*t_air
                else:
                    g_left=g_between[j-1]; matrix[j,j]+=g_left; matrix[j,j-1]-=g_left
                if j==n_layers-1:
                    matrix[j,j]+=g_out; rhs[j]+=g_out*t_amb
                else:
                    g_right=g_between[j]; matrix[j,j]+=g_right; matrix[j,j+1]-=g_right
            t_new=np.linalg.solve(matrix,rhs)
            q_in_kw=g_in*(t_air-t_new[0])/1000.0 if g_in>0 else 0.0
            q_out_kw=g_out*(t_new[-1]-t_amb)/1000.0
            q_storage_kw=float((c_j_k*(t_new-t_nodes)).sum()/dt_s/1000.0)
            residual_kw=q_in_kw-q_out_kw-q_storage_kw
            t_nodes=t_new
            q_chamber_total_kw.iloc[i]+=q_in_kw; q_ambient_total_kw.iloc[i]+=q_out_kw
            q_storage_total_kw.iloc[i]+=q_storage_kw; residual_total_kw.iloc[i]+=residual_kw
            temp_weighted_numerator.iloc[i]+=float((c_kj_k*t_nodes).sum())
            for j,(_,row_layer) in enumerate(group.iterrows()):
                node_records.append({"time_position":i,"assembly":assembly_name,"layer_index":j+1,"component":str(row_layer["component"]),
                                     "operating_state":"активне сушіння" if is_active else "пасивне охолодження",
                                     "temp_start_c":float(t_start[j]),"temp_end_c":float(t_nodes[j]),"capacity_kj_k":float(c_kj_k[j])})

    if total_capacity_kj_k<=0: raise ValueError("Сумарна теплоємність огородження має бути > 0.")
    result["stage24_wall_operating_state"]=["активне сушіння" if bool(x) else "пасивне охолодження" for x in active]
    result["stage24_wall_chamber_to_wall_kw"]=q_chamber_total_kw
    result["stage24_wall_to_ambient_kw"]=q_ambient_total_kw
    result["stage24_wall_storage_kw"]=q_storage_total_kw
    result["stage24_wall_balance_residual_kw"]=residual_total_kw
    result["stage24_wall_mean_temp_c"]=temp_weighted_numerator/total_capacity_kj_k
    result["stage24_wall_chamber_energy_kwh_interval"]=q_chamber_total_kw*dt_h
    result["stage24_wall_ambient_energy_kwh_interval"]=q_ambient_total_kw*dt_h
    result["stage24_wall_storage_energy_kwh_interval"]=q_storage_total_kw*dt_h
    result["stage24_wall_chamber_energy_kwh_cumulative"]=result["stage24_wall_chamber_energy_kwh_interval"].cumsum()
    node_df=pd.DataFrame(node_records); active_rows=result.loc[active]
    last_active_temp=float(active_rows["stage24_wall_mean_temp_c"].iloc[-1]) if not active_rows.empty else float(initial_construction_temp_c)
    summary={
        "initial_construction_temp_c":float(initial_construction_temp_c),
        "wall_temp_at_end_of_active_drying_c":last_active_temp,
        "final_capacity_weighted_wall_temp_c":float(result["stage24_wall_mean_temp_c"].iloc[-1]),
        "total_wall_capacity_kj_k":float(total_capacity_kj_k),
        "peak_chamber_to_wall_kw":float(active_rows["stage24_wall_chamber_to_wall_kw"].max()) if not active_rows.empty else 0.0,
        "chamber_to_wall_energy_kwh":float(result["stage24_wall_chamber_energy_kwh_interval"].sum()),
        "wall_to_ambient_energy_kwh_full_horizon":float(result["stage24_wall_ambient_energy_kwh_interval"].sum()),
        "wall_to_ambient_energy_kwh_active":float(result.loc[active,"stage24_wall_ambient_energy_kwh_interval"].sum()),
        "wall_storage_change_kwh_full_horizon":float(result["stage24_wall_storage_energy_kwh_interval"].sum()),
        "wall_storage_change_kwh_active":float(result.loc[active,"stage24_wall_storage_energy_kwh_interval"].sum()),
        "max_wall_energy_balance_residual_kw":float(residual_total_kw.abs().max()),
        "post_drying_boundary_condition":"внутрішня поверхня адіабатична; зовнішня поверхня охолоджується за WS10M",
    }
    return result,node_df,summary


def calculate_corrected_heat_balance_stage24(
    air_heating_profile: pd.DataFrame,
    recuperation_profile: pd.DataFrame,
    product_dynamic_profile: pd.DataFrame,
    wall_dynamic_profile: pd.DataFrame,
    step_minutes: int,
) -> tuple[pd.DataFrame, pd.DataFrame, dict[str, float | str]]:
    """
    Пункт 24C. Уточнений часовий баланс джерела.

    Порівняно з п.23:
      - стаціонарний Qdot_loss п.21 замінюється на
        нестаціонарний потік з повітря камери в огородження;
      - додається ТІЛЬКИ sensible-storage продукту;
      - latent Q_evap окремо не додається, бо він уже описаний
        ізоентальпійним охолодженням/зволоженням повітря в п.15.

    Для сценарію epsilon:
        Qdot_source,corr =
            max(Qdot_air - epsilon*Qdot_rec,max, 0)
            + Qdot_product,sens
            + Qdot_wall,chamber

    Це все ще one-way corrected model:
    отримані Qdot_product,sens і Qdot_wall,chamber не повертаються
    назад у Page-кінетику п.15. Тому п.24 є уточненим замиканням,
    але не повністю спряженою ітераційною моделлю.
    """
    if step_minutes <= 0:
        raise ValueError("Крок часу має бути > 0.")

    n = len(air_heating_profile)

    if not (
        len(recuperation_profile) == n
        and len(product_dynamic_profile) == n
        and len(wall_dynamic_profile) == n
    ):
        raise ValueError(
            "Часові профілі п.17, п.22 та п.24 мають різну довжину."
        )

    required_air = {
        "air_heating_power_kw",
        "active_drying_command",
    }

    required_rec = {
        "recup_qmax_sensible_kw",
    }

    required_product = {
        "stage24_product_sensible_storage_kw",
    }

    required_wall = {
        "stage24_wall_chamber_to_wall_kw",
    }

    checks = [
        (
            required_air,
            air_heating_profile,
            "п.17",
        ),
        (
            required_rec,
            recuperation_profile,
            "п.22",
        ),
        (
            required_product,
            product_dynamic_profile,
            "п.24 продукт",
        ),
        (
            required_wall,
            wall_dynamic_profile,
            "п.24 конструкція",
        ),
    ]

    for required, frame, name in checks:
        missing = required - set(frame.columns)
        if missing:
            raise ValueError(
                f"У {name} відсутні: "
                + ", ".join(sorted(missing))
            )

    result = air_heating_profile.copy()

    active = (
        air_heating_profile[
            "active_drying_command"
        ]
        .fillna(False)
        .astype(bool)
        .reset_index(drop=True)
    )

    q_air = pd.to_numeric(
        air_heating_profile[
            "air_heating_power_kw"
        ],
        errors="coerce",
    ).fillna(0.0).reset_index(drop=True)

    q_rec_max = pd.to_numeric(
        recuperation_profile[
            "recup_qmax_sensible_kw"
        ],
        errors="coerce",
    ).fillna(0.0).reset_index(drop=True)

    q_product = pd.to_numeric(
        product_dynamic_profile[
            "stage24_product_sensible_storage_kw"
        ],
        errors="coerce",
    ).fillna(0.0).reset_index(drop=True)

    q_wall = pd.to_numeric(
        wall_dynamic_profile[
            "stage24_wall_chamber_to_wall_kw"
        ],
        errors="coerce",
    ).fillna(0.0).reset_index(drop=True)

    dt_h = float(step_minutes) / 60.0

    epsilon_values = [
        0.0,
        0.1,
        0.2,
        0.3,
        0.4,
        0.5,
        0.6,
        0.7,
        0.8,
        0.9,
        1.0,
    ]

    rows = []

    for epsilon in epsilon_values:
        q_air_after_rec = (
            q_air
            - float(epsilon)
            * q_rec_max
        ).clip(lower=0.0)

        q_source = (
            q_air_after_rec
            + q_product
            + q_wall
        )

        q_source = q_source.where(
            active,
            0.0,
        )

        energy_kwh = float(
            (
                q_source
                * dt_h
            ).sum()
        )

        rows.append(
            {
                "effectiveness": float(epsilon),
                "air_after_rec_kwh": float(
                    (
                        q_air_after_rec
                        * dt_h
                    ).sum()
                ),
                "product_sensible_kwh": float(
                    (
                        q_product
                        * dt_h
                    ).sum()
                ),
                "dynamic_wall_load_kwh": float(
                    (
                        q_wall
                        * dt_h
                    ).sum()
                ),
                "corrected_source_energy_kwh": (
                    energy_kwh
                ),
                "peak_corrected_source_kw": float(
                    q_source.max()
                ),
            }
        )

        if epsilon in {
            0.0,
            0.5,
            1.0,
        }:
            result[
                f"stage24_corrected_source_eps_{int(epsilon*100)}_kw"
            ] = q_source.to_numpy()

    scenarios = pd.DataFrame(
        rows
    )

    summary = {
        "product_sensible_energy_kwh": float(
            (
                q_product
                * dt_h
            ).sum()
        ),
        "dynamic_wall_load_energy_kwh": float(
            (
                q_wall
                * dt_h
            ).sum()
        ),
        "corrected_source_no_rec_kwh": float(
            scenarios.loc[
                scenarios["effectiveness"] == 0.0,
                "corrected_source_energy_kwh",
            ].iloc[0]
        ),
        "corrected_source_eps50_kwh": float(
            scenarios.loc[
                scenarios["effectiveness"] == 0.5,
                "corrected_source_energy_kwh",
            ].iloc[0]
        ),
        "corrected_source_eps100_kwh": float(
            scenarios.loc[
                scenarios["effectiveness"] == 1.0,
                "corrected_source_energy_kwh",
            ].iloc[0]
        ),
        "model_status": (
            "уточнений one-way динамічний баланс; "
            "без повторної ітерації кінетики"
        ),
    }

    return result, scenarios, summary




def calculate_solar_position_stage25(
    time_index: pd.DatetimeIndex,
    latitude_deg: float,
    longitude_deg: float,
) -> pd.DataFrame:
    """
    Положення Сонця за алгоритмом NOAA.

    Результати:
      - solar_zenith_deg: зенітний кут Сонця, град;
      - solar_elevation_deg: висота Сонця над горизонтом, град;
      - solar_azimuth_deg: азимут Сонця, град від півночі за годинниковою стрілкою;
      - solar_declination_deg: сонячне схилення, град;
      - equation_of_time_min: рівняння часу, хв.
    """
    import numpy as np
    import calendar

    if not isinstance(time_index, pd.DatetimeIndex):
        time_index = pd.DatetimeIndex(time_index)

    if time_index.tz is None:
        raise ValueError(
            "Для розрахунку положення Сонця часовий ряд має містити часовий пояс."
        )

    lat_rad = np.radians(float(latitude_deg))

    rows = []

    for ts in time_index:
        year_days = 366 if calendar.isleap(ts.year) else 365

        local_hour = (
            ts.hour
            + ts.minute / 60.0
            + ts.second / 3600.0
        )

        gamma = (
            2.0 * np.pi / year_days
            * (
                ts.dayofyear
                - 1
                + (local_hour - 12.0) / 24.0
            )
        )

        eq_time_min = (
            229.18
            * (
                0.000075
                + 0.001868 * np.cos(gamma)
                - 0.032077 * np.sin(gamma)
                - 0.014615 * np.cos(2.0 * gamma)
                - 0.040849 * np.sin(2.0 * gamma)
            )
        )

        decl_rad = (
            0.006918
            - 0.399912 * np.cos(gamma)
            + 0.070257 * np.sin(gamma)
            - 0.006758 * np.cos(2.0 * gamma)
            + 0.000907 * np.sin(2.0 * gamma)
            - 0.002697 * np.cos(3.0 * gamma)
            + 0.00148 * np.sin(3.0 * gamma)
        )

        utc_offset_h = (
            ts.utcoffset().total_seconds()
            / 3600.0
        )

        time_offset_min = (
            eq_time_min
            + 4.0 * float(longitude_deg)
            - 60.0 * utc_offset_h
        )

        true_solar_time_min = (
            local_hour * 60.0
            + time_offset_min
        ) % 1440.0

        hour_angle_deg = (
            true_solar_time_min / 4.0
            - 180.0
        )

        hour_angle_rad = np.radians(
            hour_angle_deg
        )

        cos_zenith = (
            np.sin(lat_rad)
            * np.sin(decl_rad)
            + np.cos(lat_rad)
            * np.cos(decl_rad)
            * np.cos(hour_angle_rad)
        )

        cos_zenith = float(
            np.clip(
                cos_zenith,
                -1.0,
                1.0,
            )
        )

        zenith_rad = np.arccos(
            cos_zenith
        )

        zenith_deg = float(
            np.degrees(
                zenith_rad
            )
        )

        elevation_deg = (
            90.0
            - zenith_deg
        )

        # Азимут: 0° — північ, 90° — схід, 180° — південь.
        azimuth_rad = np.arctan2(
            np.sin(hour_angle_rad),
            (
                np.cos(hour_angle_rad)
                * np.sin(lat_rad)
                - np.tan(decl_rad)
                * np.cos(lat_rad)
            ),
        )

        azimuth_deg = (
            np.degrees(
                azimuth_rad
            )
            + 180.0
        ) % 360.0

        rows.append(
            {
                "equation_of_time_min": float(
                    eq_time_min
                ),
                "solar_declination_deg": float(
                    np.degrees(
                        decl_rad
                    )
                ),
                "solar_hour_angle_deg": float(
                    hour_angle_deg
                ),
                "solar_zenith_deg": float(
                    zenith_deg
                ),
                "solar_elevation_deg": float(
                    elevation_deg
                ),
                "solar_azimuth_deg": float(
                    azimuth_deg
                ),
            }
        )

    return pd.DataFrame(
        rows,
        index=time_index,
    )


def calculate_collector_plane_irradiance_stage25(
    weather_df: pd.DataFrame,
    latitude_deg: float,
    longitude_deg: float,
    tilt_deg: float,
    surface_azimuth_deg: float,
    ground_albedo: float,
) -> pd.DataFrame:
    """
    Перерахунок GHI, DNI та DHI з горизонтальної площини
    на площину нерухомого плоского колектора.

    Використовується ізотропна модель небосхилу:

        G_POA = G_b + G_d + G_g

        G_b = DNI * max(cos(theta), 0)

        G_d = DHI * (1 + cos(beta))/2

        G_g = GHI * rho_g * (1 - cos(beta))/2

    де:
      beta — кут нахилу колектора до горизонту;
      theta — кут падіння прямого випромінювання;
      rho_g — альбедо поверхні землі.
    """
    import numpy as np

    required = {
        "ALLSKY_SFC_SW_DWN",
        "ALLSKY_SFC_SW_DNI",
        "ALLSKY_SFC_SW_DIFF",
        "T2M",
    }

    missing = required - set(
        weather_df.columns
    )

    if missing:
        raise ValueError(
            "Для етапу 25 відсутні погодні параметри: "
            + ", ".join(
                sorted(missing)
            )
        )

    if not (0.0 <= float(tilt_deg) <= 90.0):
        raise ValueError(
            "Кут нахилу колектора β має бути в межах 0–90°."
        )

    if not (0.0 <= float(surface_azimuth_deg) <= 360.0):
        raise ValueError(
            "Азимут колектора γ має бути в межах 0–360°."
        )

    if not (0.0 <= float(ground_albedo) <= 1.0):
        raise ValueError(
            "Альбедо ρg має бути в межах 0–1."
        )

    result = weather_df.copy()

    solar_position = calculate_solar_position_stage25(
        time_index=result.index,
        latitude_deg=float(
            latitude_deg
        ),
        longitude_deg=float(
            longitude_deg
        ),
    )

    for col in solar_position.columns:
        result[col] = (
            solar_position[col]
        )

    ghi = pd.to_numeric(
        result[
            "ALLSKY_SFC_SW_DWN"
        ],
        errors="coerce",
    ).clip(lower=0.0)

    dni = pd.to_numeric(
        result[
            "ALLSKY_SFC_SW_DNI"
        ],
        errors="coerce",
    ).clip(lower=0.0)

    dhi = pd.to_numeric(
        result[
            "ALLSKY_SFC_SW_DIFF"
        ],
        errors="coerce",
    ).clip(lower=0.0)

    beta_rad = np.radians(
        float(tilt_deg)
    )

    zenith_rad = np.radians(
        result[
            "solar_zenith_deg"
        ].to_numpy(
            dtype=float
        )
    )

    solar_azimuth_rad = np.radians(
        result[
            "solar_azimuth_deg"
        ].to_numpy(
            dtype=float
        )
    )

    surface_azimuth_rad = np.radians(
        float(
            surface_azimuth_deg
        )
    )

    cos_aoi = (
        np.cos(
            zenith_rad
        )
        * np.cos(
            beta_rad
        )
        + np.sin(
            zenith_rad
        )
        * np.sin(
            beta_rad
        )
        * np.cos(
            solar_azimuth_rad
            - surface_azimuth_rad
        )
    )

    sun_above_horizon = (
        result[
            "solar_elevation_deg"
        ].to_numpy(
            dtype=float
        )
        > 0.0
    )

    cos_aoi = np.where(
        sun_above_horizon,
        np.maximum(
            cos_aoi,
            0.0,
        ),
        0.0,
    )

    aoi_deg = np.degrees(
        np.arccos(
            np.clip(
                cos_aoi,
                0.0,
                1.0,
            )
        )
    )

    poa_beam = (
        dni.to_numpy(
            dtype=float
        )
        * cos_aoi
    )

    poa_sky_diffuse = (
        dhi.to_numpy(
            dtype=float
        )
        * (
            1.0
            + np.cos(
                beta_rad
            )
        )
        / 2.0
    )

    poa_ground = (
        ghi.to_numpy(
            dtype=float
        )
        * float(
            ground_albedo
        )
        * (
            1.0
            - np.cos(
                beta_rad
            )
        )
        / 2.0
    )

    poa_global = (
        poa_beam
        + poa_sky_diffuse
        + poa_ground
    )

    result[
        "collector_tilt_deg"
    ] = float(
        tilt_deg
    )

    result[
        "collector_surface_azimuth_deg"
    ] = float(
        surface_azimuth_deg
    )

    result[
        "collector_ground_albedo"
    ] = float(
        ground_albedo
    )

    result[
        "collector_aoi_deg"
    ] = aoi_deg

    result[
        "collector_poa_beam_w_m2"
    ] = poa_beam

    result[
        "collector_poa_sky_diffuse_w_m2"
    ] = poa_sky_diffuse

    result[
        "collector_poa_ground_w_m2"
    ] = poa_ground

    result[
        "collector_poa_global_w_m2"
    ] = poa_global

    return result


def calculate_collector_useful_power_stage25(
    collector_resource_df: pd.DataFrame,
    eta0: float,
    a1_w_m2_k: float,
    a2_w_m2_k2: float,
    inlet_fluid_temperature_c,
    collector_area_m2: float | None = None,
    fluid_rise_k: float = 0.0,
) -> tuple[pd.DataFrame, dict[str, float | str]]:
    """
    Корисна теплова потужність плоского рідинного колектора
    за спрощеною квадратичною характеристикою ISO 9806.

    Питома корисна потужність:

        q_u = max[
            eta0 * G_POA
            - a1 * (T_m - T_a)
            - a2 * (T_m - T_a)^2,
            0
        ],   T_m = T_i + dT_col/2

    де:
      eta0 — оптичний ККД за нульової різниці температур;
      a1 — лінійний коефіцієнт теплових втрат, Вт/(м²·К);
      a2 — квадратичний коефіцієнт, Вт/(м²·К²);
      T_m — середня температура теплоносія в колекторі, °C
            (за ISO 9806 a1 та a2 віднесені саме до неї);
      T_i — температура теплоносія на вході в колектор, °C;
      dT_col — підігрів теплоносія в колекторі, К (сценарне припущення);
      T_a — температура зовнішнього повітря, °C;
      G_POA — опромінення в площині колектора, Вт/м².

    Поправка IAM на кут падіння на цьому етапі не вводиться,
    якщо немає паспортної IAM-характеристики конкретного колектора.
    """
    import numpy as np

    required = {
        "collector_poa_global_w_m2",
        "T2M",
    }

    missing = required - set(
        collector_resource_df.columns
    )

    if missing:
        raise ValueError(
            "Для розрахунку колектора відсутні: "
            + ", ".join(
                sorted(missing)
            )
        )

    if not (
        0.0
        < float(
            eta0
        )
        <= 1.0
    ):
        raise ValueError(
            "η0 має бути в межах 0<η0≤1."
        )

    if float(
        a1_w_m2_k
    ) < 0:
        raise ValueError(
            "a1 не може бути від'ємним."
        )

    if float(
        a2_w_m2_k2
    ) < 0:
        raise ValueError(
            "a2 не може бути від'ємним."
        )

    if float(fluid_rise_k) < 0:
        raise ValueError(
            "Підігрів теплоносія ΔTcol не може бути від'ємним."
        )

    result = collector_resource_df.copy()

    if isinstance(
        inlet_fluid_temperature_c,
        pd.Series,
    ):
        t_in = pd.to_numeric(
            inlet_fluid_temperature_c,
            errors="coerce",
        ).reindex(
            result.index
        )
    else:
        t_in = pd.Series(
            float(
                inlet_fluid_temperature_c
            ),
            index=result.index,
            dtype="float64",
        )

    t_amb = pd.to_numeric(
        result["T2M"],
        errors="coerce",
    )

    g_poa = pd.to_numeric(
        result[
            "collector_poa_global_w_m2"
        ],
        errors="coerce",
    ).clip(lower=0.0)

    t_mean = t_in + float(fluid_rise_k) / 2.0

    delta_t_k = (
        t_mean
        - t_amb
    )

    q_useful_w_m2_raw = (
        float(
            eta0
        )
        * g_poa
        - float(
            a1_w_m2_k
        )
        * delta_t_k
        - float(
            a2_w_m2_k2
        )
        * delta_t_k.pow(2)
    )

    q_useful_w_m2 = (
        q_useful_w_m2_raw
        .clip(lower=0.0)
    )

    eta_inst = pd.Series(
        np.nan,
        index=result.index,
        dtype="float64",
    )

    positive_g = (
        g_poa > 0
    )

    eta_inst.loc[
        positive_g
    ] = (
        q_useful_w_m2.loc[
            positive_g
        ]
        / g_poa.loc[
            positive_g
        ]
    )

    result[
        "collector_inlet_fluid_temp_c"
    ] = t_in

    result[
        "collector_mean_fluid_temp_c"
    ] = t_mean

    result[
        "collector_delta_t_k"
    ] = delta_t_k

    result[
        "collector_eta_instantaneous"
    ] = eta_inst

    result[
        "collector_useful_specific_kw_m2"
    ] = (
        q_useful_w_m2
        / 1000.0
    )

    result[
        "collector_useful_specific_raw_kw_m2"
    ] = (
        q_useful_w_m2_raw
        / 1000.0
    )

    dt_h = None

    if len(result.index) >= 2:
        dt_h = (
            (
                result.index[1]
                - result.index[0]
            ).total_seconds()
            / 3600.0
        )

    if dt_h is None or dt_h <= 0:
        raise ValueError(
            "Не вдалося визначити часовий крок профілю."
        )

    result[
        "collector_useful_specific_energy_kwh_m2_interval"
    ] = (
        result[
            "collector_useful_specific_kw_m2"
        ]
        * dt_h
    )

    total_specific_energy_kwh_m2 = float(
        result[
            "collector_useful_specific_energy_kwh_m2_interval"
        ].sum()
    )

    if (
        collector_area_m2 is not None
        and pd.notna(
            collector_area_m2
        )
        and float(
            collector_area_m2
        ) > 0
    ):
        area = float(
            collector_area_m2
        )

        result[
            "collector_useful_power_kw"
        ] = (
            result[
                "collector_useful_specific_kw_m2"
            ]
            * area
        )

        result[
            "collector_useful_energy_kwh_interval"
        ] = (
            result[
                "collector_useful_power_kw"
            ]
            * dt_h
        )

        total_energy_kwh = float(
            result[
                "collector_useful_energy_kwh_interval"
            ].sum()
        )

        peak_power_kw = float(
            result[
                "collector_useful_power_kw"
            ].max()
        )

    else:
        area = float("nan")
        total_energy_kwh = float("nan")
        peak_power_kw = float("nan")

    summary = {
        "collector_area_m2": area,
        "eta0": float(
            eta0
        ),
        "a1_w_m2_k": float(
            a1_w_m2_k
        ),
        "a2_w_m2_k2": float(
            a2_w_m2_k2
        ),
        "fluid_rise_k": float(
            fluid_rise_k
        ),
        "total_specific_energy_kwh_m2": (
            total_specific_energy_kwh_m2
        ),
        "peak_specific_power_kw_m2": float(
            result[
                "collector_useful_specific_kw_m2"
            ].max()
        ),
        "total_useful_energy_kwh": (
            total_energy_kwh
        ),
        "peak_useful_power_kw": (
            peak_power_kw
        ),
        "iam_status": (
            "IAM не враховано: потрібна паспортна "
            "кутова характеристика конкретного колектора"
        ),
    }

    return result, summary




# ============================================================================
# ЕТАПИ 26–29. НАВАНТАЖЕННЯ -> ВЛАСТИВОСТІ -> АВТОПІДБІР -> ДИНАМІЧНА ПЕРЕВІРКА
# ============================================================================

def stage26_upstream_fingerprint(state, latitude: float, longitude: float, step_minutes: int) -> str:
    """Інвалідує результати п.26–29 після зміни п.21/24/25 або геометрії.

    Використовуються тільки розрахунково значимі поля, щоб не хешувати всі
    службові таблиці Streamlit.
    """
    import hashlib
    digest=hashlib.sha256()
    sources=(
      ('stage24_corrected_heat_balance_profile',
       ('stage24_corrected_source_eps_0_kw','stage24_corrected_source_eps_50_kw',
        'stage24_corrected_source_eps_100_kw','operating_mode')),
      ('stage25_collector_resource_profile',
       ('T2M','T2MDEW','collector_poa_global_w_m2')),
      ('heat_loss_profile',('heat_loss_ua_total_w_k','h_outside_w_m2_k','heat_loss_ws10m_m_s')),
      ('heat_loss_envelope',('assembly','area_m2','r_layers_m2_k_w')),
    )
    for state_key, columns in sources:
        frame=state[state_key]
        actual=[col for col in columns if col in frame.columns]
        digest.update(state_key.encode())
        digest.update(pd.util.hash_pandas_object(frame[actual],index=True).values.tobytes())
    digest.update(repr(sorted(state['stage25_collector_parameters'].items())).encode())
    digest.update(repr(sorted(state['dryer_geometry'].items())).encode())
    digest.update(repr((float(latitude),float(longitude),int(step_minutes))).encode())
    return digest.hexdigest()


def pcm_specific_enthalpy_kj_kg_stage27(temperature_c: float, cfg: dict) -> float:
    """Ентальпійна модель PCM (ефективна теплоємність у діапазоні фазового переходу).

    h(T_s)=0; нижче T_s — тверда фаза; вище T_l — рідка.
    Параметри сценарні, їх слід замінити паспортними/експериментальними.
    """
    t = float(temperature_c)
    ts, tl = float(cfg['pcm_solidus_c']), float(cfg['pcm_liquidus_c'])
    cs, cl = float(cfg['pcm_cp_solid_kj_kg_k']), float(cfg['pcm_cp_liquid_kj_kg_k'])
    latent = float(cfg['pcm_latent_kj_kg'])
    c_mid = (cs+cl)/2.0
    if t <= ts:
        return cs*(t-ts)
    if t < tl:
        return (c_mid + latent/(tl-ts))*(t-ts)
    return (c_mid*(tl-ts) + latent + cl*(t-tl))


def pcm_temperature_from_h_stage27(enthalpy_kj_kg: float, cfg: dict) -> float:
    ts, tl = float(cfg['pcm_solidus_c']), float(cfg['pcm_liquidus_c'])
    cs, cl = float(cfg['pcm_cp_solid_kj_kg_k']), float(cfg['pcm_cp_liquid_kj_kg_k'])
    latent = float(cfg['pcm_latent_kj_kg'])
    cm = 0.5*(cs+cl)
    h_l = cm*(tl-ts)+latent
    h = float(enthalpy_kj_kg)
    if h <= 0: return ts+h/cs
    if h < h_l: return ts + h/(cm+latent/(tl-ts))
    return tl+(h-h_l)/cl


def pcm_effective_cp_stage27(temperature_c: float, cfg: dict) -> float:
    t = float(temperature_c)
    ts, tl = float(cfg['pcm_solidus_c']), float(cfg['pcm_liquidus_c'])
    if t <= ts: return float(cfg['pcm_cp_solid_kj_kg_k'])
    if t >= tl: return float(cfg['pcm_cp_liquid_kj_kg_k'])
    return (0.5*(float(cfg['pcm_cp_solid_kj_kg_k']) + float(cfg['pcm_cp_liquid_kj_kg_k']))
            + float(cfg['pcm_latent_kj_kg'])/(tl-ts))


def stage26_prepare_load_profile(
    heat24: pd.DataFrame,
    collector25: pd.DataFrame,
    heatloss21: pd.DataFrame,
    geometry: dict,
    recuperation_effectiveness: float,
    night_mode: str,
    dewpoint_extra_k: float,
    night_margin_k: float,
    surface_air_offset_k: float,
    night_min_air_c: float,
    air_changes_per_h: float,
    envelope_assemblies: pd.DataFrame | None = None,
    night_h_inside_w_m2_k: float = 2.5,
    night_h_outside_min_w_m2_k: float = 5.0,
) -> tuple[pd.DataFrame, dict]:
    """Етап 26: денна потреба з п.24 + окрема оцінка НІЧНОЇ теплопередачі.

    У п.21 heat_loss_ua_total_w_k розраховується тільки для інтервалів
    активного сушіння, тобто вночі він обґрунтовано є NaN. Для ночі
    використовуємо конструкцію огородження з п.20/21 і сценарну природну
    конвекцію всередині камери. Зовнішню конвекцію беремо з п.21;
    у штиль використовуємо нижню сценарну межу природної конвекції.

    Це НЕ валідація захисту від конденсації: RH камери та T поверхонь
    поки не вимірюються. h_in та h_out,min — проєктні припущення.
    """
    import numpy as np

    if recuperation_effectiveness not in (0.0, 0.5, 1.0):
        raise ValueError('У п.24 доступні сценарії рекуперації 0, 50, 100 %.')
    if night_mode not in ('Захист від конденсації', 'Без нічного теплопідтримання'):
        raise ValueError('Невідомий режим ночі.')
    for name, value in (
        ('Поправка точки роси', dewpoint_extra_k),
        ('Температурний запас', night_margin_k),
        ('Поправка температури поверхні', surface_air_offset_k),
        ('Кратність повітрообміну', air_changes_per_h),
    ):
        if not np.isfinite(value) or value < 0:
            raise ValueError(f'{name}: потрібне скінченне невід’ємне значення.')
    for name, value in (
        ('Нічний h внутрішній', night_h_inside_w_m2_k),
        ('Мінімальний нічний h зовнішній', night_h_outside_min_w_m2_k),
    ):
        if not np.isfinite(value) or value <= 0:
            raise ValueError(f'{name}: потрібне скінченне додатне значення.')
    if not np.isfinite(night_min_air_c):
        raise ValueError('Мінімальна нічна температура повинна бути скінченна.')

    if (not heat24.index.equals(collector25.index)
            or not heat24.index.equals(heatloss21.index)):
        raise ValueError('Часові індекси п.21, 24 і 25 різні. Перерахуй попередні етапи.')
    key = f'stage24_corrected_source_eps_{int(recuperation_effectiveness*100)}_kw'
    required = [
        (heat24, {key,'operating_mode'}, '24'),
        (collector25, {'collector_poa_global_w_m2','T2M','T2MDEW'}, '25'),
        (heatloss21, {'heat_loss_ua_total_w_k'}, '21'),
    ]
    for df, cols, name in required:
        missing = cols-set(df.columns)
        if missing:
            raise ValueError(f'У п.{name} відсутні: '+', '.join(sorted(missing)))

    result = pd.DataFrame(index=heat24.index)
    result['ambient_c'] = pd.to_numeric(collector25['T2M'], errors='coerce')
    result['ambient_dewpoint_c'] = pd.to_numeric(collector25['T2MDEW'], errors='coerce')
    result['poa_w_m2'] = pd.to_numeric(
        collector25['collector_poa_global_w_m2'], errors='coerce').clip(lower=0)
    result['envelope_ua_w_k'] = pd.to_numeric(
        heatloss21['heat_loss_ua_total_w_k'], errors='coerce').clip(lower=0)
    result['envelope_ua_origin'] = 'Етап 21: активне сушіння'
    is_night = heat24['operating_mode'].eq('Нічний режим')
    result['phase'] = 'Сушіння / теплопідтримання'
    result['operating_mode'] = heat24['operating_mode']
    result['required_drying_kw'] = pd.to_numeric(heat24[key], errors='coerce').clip(lower=0)
    result.loc[is_night, 'required_drying_kw'] = 0.0
    result['night_setpoint_c'] = np.nan
    result['night_dewpoint_scenario_c'] = np.nan
    result['night_loss_envelope_kw'] = 0.0
    result['night_loss_air_exchange_kw'] = 0.0
    result['night_maintenance_kw'] = 0.0

    def verify_finite(column: str, mask=None, display_name: str | None = None) -> None:
        values = pd.to_numeric(result[column], errors='coerce')
        if mask is None:
            mask = pd.Series(True,index=result.index)
        invalid = mask & ~pd.Series(np.isfinite(values.to_numpy(dtype=float)),index=result.index)
        if invalid.any():
            timestamps = ', '.join(map(str, result.index[invalid][:3].tolist()))
            raise ValueError(
                f'П.26: некоректний параметр «{display_name or column}» '
                f'({int(invalid.sum())} інтервалів; перші: {timestamps}). '
                'Перевір відповідні вихідні дані попереднього етапу.'
            )

    verify_finite('ambient_c',display_name='T2M NASA (етап 25)')
    verify_finite('poa_w_m2',display_name='опромінення площини колектора (етап 25)')
    verify_finite('required_drying_kw', ~is_night,
                  display_name='потужність сушіння (етап 24)')

    if night_mode == 'Захист від конденсації' and is_night.any():
        verify_finite('ambient_dewpoint_c',is_night,
                      display_name='T2MDEW NASA (ніч)')
        if envelope_assemblies is None or envelope_assemblies.empty:
            raise ValueError(
                'Нічні UA неможливо визначити: немає складу вузлів огородження '
                '(heat_loss_envelope з п.21). Повтори п.21 після п.20.'
            )
        cols = {'assembly','area_m2','r_layers_m2_k_w'}
        if missing := cols-set(envelope_assemblies.columns):
            raise ValueError('Для нічного UA у вузлах огородження відсутні: '
                             + ', '.join(sorted(missing)))
        env = envelope_assemblies.copy()
        for c in ('area_m2','r_layers_m2_k_w'):
            env[c] = pd.to_numeric(env[c],errors='coerce')
        if (not np.isfinite(env[['area_m2','r_layers_m2_k_w']].to_numpy(dtype=float)).all()
                or (env['area_m2']<=0).any() or (env['r_layers_m2_k_w']<0).any()):
            raise ValueError('Некоректні площі або опори шарів конструкції з п.21.')

        # h_out п.21 визначено за WS10M. У штиль формула примусової
        # конвекції повертає NaN; це не означає нульової тепловіддачі.
        # Якщо вітер пропущено в NASA, не підміняємо його константою.
        ws = pd.to_numeric(heatloss21.get('heat_loss_ws10m_m_s',
                           pd.Series(np.nan,index=result.index)), errors='coerce')
        h_forced = pd.to_numeric(heatloss21.get('h_outside_w_m2_k',
                           pd.Series(np.nan,index=result.index)),errors='coerce')
        invalid_ws = is_night & (~pd.Series(np.isfinite(ws.to_numpy(dtype=float)),index=result.index)
                                  | (ws<0))
        if invalid_ws.any():
            timestamps = ', '.join(map(str,result.index[invalid_ws][:3]))
            raise ValueError('П.26: у п.21 відсутня/некоректна нічна WS10M NASA: '
                             + timestamps)
        invalid_h = is_night & (ws>0) & ~pd.Series(
            np.isfinite(h_forced.to_numpy(dtype=float)),index=result.index)
        if invalid_h.any():
            timestamps=', '.join(map(str,result.index[invalid_h][:3]))
            raise ValueError('П.26: не обчислено зовнішній h п.21 при додатному вітрі: '
                             + timestamps)
        # Сценарна нижня межа зовнішнього h; окремого обліку радіації немає.
        h_out_night = h_forced.clip(lower=float(night_h_outside_min_w_m2_k))
        h_out_night = h_out_night.where(ws>0,float(night_h_outside_min_w_m2_k))
        h_out_night = h_out_night.loc[is_night]
        ua_night = pd.Series(0.0,index=result.index[is_night],dtype=float)
        for _, wall in env.iterrows():
            resistance = (1.0/float(night_h_inside_w_m2_k)
                          + float(wall['r_layers_m2_k_w']) + 1.0/h_out_night)
            ua_night += float(wall['area_m2']) / resistance
        result.loc[is_night,'envelope_ua_w_k'] = ua_night
        result.loc[is_night,'envelope_ua_origin'] = 'Ніч: R шарів + сценарні h'
        verify_finite('envelope_ua_w_k',is_night,display_name='нічний UA огородження')

        tdp_night = result.loc[is_night,'ambient_dewpoint_c'] + float(dewpoint_extra_k)
        setpoint_night = np.maximum(float(night_min_air_c),
            tdp_night + float(night_margin_k) + float(surface_air_offset_k))
        result.loc[is_night,'night_dewpoint_scenario_c'] = tdp_night
        result.loc[is_night,'night_setpoint_c'] = setpoint_night
        delta_t = (pd.Series(setpoint_night,index=result.index[is_night])
                   - result.loc[is_night,'ambient_c']).clip(lower=0.0)
        mdot_air_kg_s = (1.20 * float(geometry['chamber_volume_m3'])
                          * float(air_changes_per_h)/3600.0)
        result.loc[is_night,'night_loss_envelope_kw'] = (
            ua_night*delta_t/1000.0)
        result.loc[is_night,'night_loss_air_exchange_kw'] = (
            mdot_air_kg_s*1.006*delta_t)
        result.loc[is_night,'night_maintenance_kw'] = (
            result.loc[is_night,'night_loss_envelope_kw']
            + result.loc[is_night,'night_loss_air_exchange_kw'])

    result['thermal_demand_kw'] = (
        result['required_drying_kw']+result['night_maintenance_kw'])
    verify_finite('thermal_demand_kw',display_name='повна теплова потреба')
    dt_h = ((result.index[1]-result.index[0]).total_seconds()/3600.0
            if len(result)>1 else 1.0/6.0)
    summary = {
      'day_heat_kwh':float(result['required_drying_kw'].sum()*dt_h),
      'night_heat_kwh':float(result['night_maintenance_kw'].sum()*dt_h),
      'total_heat_kwh':float(result['thermal_demand_kw'].sum()*dt_h),
      'peak_heat_kw':float(result['thermal_demand_kw'].max()),
      'night_hours':float(is_night.sum()*dt_h),
      'night_mean_ua_w_k':(
          float(result.loc[is_night,'envelope_ua_w_k'].mean())
          if night_mode == 'Захист від конденсації' and is_night.any() else float('nan')),
      'night_h_inside_assumed_w_m2_k':float(night_h_inside_w_m2_k),
      'night_h_outside_min_assumed_w_m2_k':float(night_h_outside_min_w_m2_k),
      'night_dewpoint_basis':'NASA T2MDEW + сценарний запас; НЕ виміряна точка роси у камері',
      'night_control_limitation':'Стаціонарна оцінка; поверхневі T стінки, RH в камері, сорбція і нічна кінетика ще не спряжені',
    }
    return result, summary


def stage26_build_precharge_profile(
    process_start: pd.Timestamp,
    precharge_days: int,
    latitude: float, longitude: float,
    step_minutes: int,
    collector_params: dict,
) -> pd.DataFrame:
    """NASA POWER для ДІЙСНИХ попередніх діб; часові ряди не повторюються штучно."""
    if not (0 <= precharge_days <= 7):
        raise ValueError('Кількість діб попереднього заряду: 0–7.')
    if precharge_days == 0: return pd.DataFrame()
    start = process_start-pd.Timedelta(days=int(precharge_days))
    idx = pd.date_range(start=start, end=process_start, freq=f'{int(step_minutes)}min', inclusive='left')
    timeline = pd.DataFrame(index=idx)
    timeline['operating_mode'] = 'Попередній заряд'
    timeline['elapsed_hours'] = (idx-idx[0]).total_seconds()/3600.0
    hourly, _status, _url, _meta = fetch_nasa_power(
        float(latitude), float(longitude), start.isoformat(),
        process_start.isoformat(), str(process_start.tz))
    weather = build_10min_weather(hourly, timeline)
    solar = calculate_collector_plane_irradiance_stage25(
        weather_df=weather, latitude_deg=float(latitude), longitude_deg=float(longitude),
        tilt_deg=float(collector_params['tilt_deg']),
        surface_azimuth_deg=float(collector_params['azimuth_deg']),
        ground_albedo=float(collector_params['ground_albedo']))
    result = pd.DataFrame(index=idx)
    result['ambient_c'] = solar['T2M']
    result['poa_w_m2'] = solar['collector_poa_global_w_m2'].clip(lower=0)
    result['thermal_demand_kw'] = 0.0
    # Складові потрібні етапу 32, якщо нахил ФЕМ відрізняється від нахилу колектора.
    for col in ('ALLSKY_SFC_SW_DWN','ALLSKY_SFC_SW_DNI','ALLSKY_SFC_SW_DIFF'):
        result[col] = pd.to_numeric(solar[col], errors='coerce')
    result['phase'] = 'Попередній заряд'
    result['operating_mode'] = 'Попередній заряд'
    if not result[['ambient_c','poa_w_m2']].notna().all().all():
        raise ValueError('NASA не повернув повні дані для попереднього заряду.')
    return result


def stage27_validate_design(cfg: dict) -> None:
    required_positive = ('water_density_kg_m3','water_cp_kj_kg_k','pcm_density_kg_m3',
        'pcm_cp_solid_kj_kg_k','pcm_cp_liquid_kj_kg_k','pcm_latent_kj_kg',
        'pcm_conductivity_w_m_k','pcm_plate_thickness_m','pcm_water_h_w_m2_k',
        'insulation_conductivity_w_m_k','insulation_thickness_m','tank_aspect_h_d',
        'water_h_w_m2_k','outside_h_w_m2_k', 'pcm_packing_fraction')
    for k in required_positive:
        if not float(cfg[k])>0: raise ValueError(f'{k}: потрібне додатне значення.')
    if not float(cfg['pcm_liquidus_c'])>float(cfg['pcm_solidus_c']):
        raise ValueError('T кінця плавлення PCM має перевищувати T початку.')
    if not float(cfg['hx_design_approach_k']) >= float(cfg['hx_min_approach_k']):
        raise ValueError('Розрахунковий напір HX має бути не меншим за мінімальний.')
    if not 0 < float(cfg['pcm_packing_fraction']) <= 1:
        raise ValueError('Частка PCM у капсулах повинна бути у (0;1].')
    if not 0 <= float(cfg['tank_freeboard_fraction']) < .3:
        raise ValueError('Вільний об’єм бака повинен бути менше 30 %.')
    if not 0 < float(cfg['collector_loop_eff']) <= 1:
        raise ValueError('ККД колекторного контуру повинен бути у (0;1].')
    if float(cfg['collector_inlet_offset_k']) < 0 or float(cfg['collector_on_w_m2']) < 0:
        raise ValueError('Параметри керування колектором повинні бути невід’ємні.')
    if not float(cfg['tank_max_c']) > float(cfg['drying_air_c']) + float(cfg['hx_min_approach_k']):
        raise ValueError('Максимальна T бака повинна перевищувати T сушіння + мін. напір теплообмінника.')


def stage27_derive_geometry_and_transfer(
    water_volume_m3: float,
    pcm_mass_kg: float,
    cfg: dict,
    peak_heat_kw: float,
) -> dict:
    """З geometry: Atank, UAбак, A_pcm, UAвода–PCM, UAмін HX.

    Циліндричний бак H/D=const, площа всіх поверхонь; капсули PCM — плоскі пластини,
    обидві сторони працюють на теплообмін. Спрощення не враховує 3D-мости і стратифікацію.
    """
    import math
    stage27_validate_design(cfg)
    if water_volume_m3 <= 0 or pcm_mass_kg < 0:
        raise ValueError('Об’єм води має бути >0, а маса PCM — ≥0.')
    module_volume = pcm_mass_kg/float(cfg['pcm_density_kg_m3'])/float(cfg['pcm_packing_fraction'])
    gross_volume = (water_volume_m3+module_volume)/(1-float(cfg['tank_freeboard_fraction']))
    h_by_d = float(cfg['tank_aspect_h_d'])
    d = (4*gross_volume/(math.pi*h_by_d))**(1/3)
    h = d*h_by_d
    area = math.pi*d*h + math.pi*d*d/2
    resistance_areal = (1/float(cfg['water_h_w_m2_k'])
        + float(cfg['insulation_thickness_m'])/float(cfg['insulation_conductivity_w_m_k'])
        + 1/float(cfg['outside_h_w_m2_k']))
    ua_tank = area/resistance_areal + float(cfg['extra_piping_ua_w_k'])
    volume_pcm = pcm_mass_kg/float(cfg['pcm_density_kg_m3'])
    a_pcm = 2*volume_pcm/float(cfg['pcm_plate_thickness_m']) if pcm_mass_kg>0 else 0.0
    r_pcm = (1/float(cfg['pcm_water_h_w_m2_k'])
        + float(cfg['pcm_plate_thickness_m'])/(4*float(cfg['pcm_conductivity_w_m_k'])))
    ua_pcm = a_pcm/r_pcm if pcm_mass_kg>0 else 0.0
    t_cut = float(cfg['drying_air_c']) + float(cfg['hx_min_approach_k'])
    # UA_HX підібрано на пікову потребу за РОЗРАХУНКОВОГО напору. Якщо бак
    # холодніший за T_повітря + цей напір, теплообмінник обмежує потужність.
    ua_hx_design = (float(peak_heat_kw)*1000.0/float(cfg['hx_design_approach_k'])
                    if peak_heat_kw>0 else 0.0)
    bi_pcm = float(cfg['pcm_water_h_w_m2_k'])*float(cfg['pcm_plate_thickness_m'])/(2*float(cfg['pcm_conductivity_w_m_k']))
    return dict(tank_internal_volume_m3=gross_volume, tank_diameter_m=d,
        tank_height_m=h, tank_outer_area_m2=area, pcm_modules_volume_m3=module_volume,
        pcm_surface_m2=a_pcm, pcm_biot=bi_pcm, tank_ua_w_k=ua_tank,
        pcm_ua_w_k=ua_pcm, tank_cutoff_c=t_cut, hx_ua_w_k=ua_hx_design)


def stage27_energy_per_unit_design(cfg: dict) -> tuple[float,float]:
    """Вихід: кВт·год/м³ води, кВт·год/кг PCM в [Tcut,Tmax]."""
    stage27_validate_design(cfg)
    tc = float(cfg['drying_air_c']) + float(cfg['hx_min_approach_k'])
    tm = float(cfg['tank_max_c'])
    water_kwh_m3 = (float(cfg['water_density_kg_m3'])*float(cfg['water_cp_kj_kg_k'])
                    *(tm-tc)/3600.0)
    pcm_kwh_kg = (pcm_specific_enthalpy_kj_kg_stage27(tm,cfg)
                  -pcm_specific_enthalpy_kj_kg_stage27(tc,cfg))/3600.0
    if pcm_kwh_kg<=0: raise ValueError('У робочому діапазоні PCM не має доступної теплоти.')
    return water_kwh_m3, pcm_kwh_kg


def stage28_max_subarray_deficit_kwh(values) -> float:
    """Позитивний максимум сумарного дефіциту (Kadane)."""
    running = peak = 0.0
    for value in values:
        running = max(0.0, running+float(value))
        peak = max(peak,running)
    return peak


def stage28_preliminary_energy_target(
    process_input: pd.DataFrame,
    cfg: dict,
    collector: dict,
    step_minutes: int,
    reserve: float,
    usable_fraction: float,
) -> dict:
    """Попередня оцінка: фіксована T середнього колектора, без ефекту заповнення бака."""
    if reserve<1.0 or not 0<usable_fraction<=1.0:
        raise ValueError('Коефіцієнт запасу ≥1, частка використання 0…1.')
    area=float(collector['gross_area_m2'])
    t_design = 0.5*(float(cfg['tank_max_c'])+float(cfg['drying_air_c'])+float(cfg['hx_min_approach_k']))
    offer=[]
    for _, row in process_input.iterrows():
        q = stage28_collector_specific_w_m2(float(row['poa_w_m2']),float(row['ambient_c']),
                    t_design+float(cfg['collector_inlet_offset_k']), collector,
                    float(cfg['collector_on_w_m2']))
        offer.append(q*area*float(cfg['collector_loop_eff'])/1000.0)
    dt_h=step_minutes/60.0
    # Без розрахунку втрат конкретного бака: вони з'являться в перевірці кожного варіанта.
    deficit=(process_input['thermal_demand_kw'].to_numpy(dtype=float)-__import__('numpy').array(offer))*dt_h
    peak=stage28_max_subarray_deficit_kwh(deficit)
    return {'gross_demand_kwh':float(process_input['thermal_demand_kw'].sum()*dt_h),
      'collector_energy_reference_kwh':float(sum(offer)*dt_h),
      'maximum_consecutive_deficit_kwh':peak,
      'initial_target_kwh':max(.4,peak*reserve/usable_fraction),
      'fixed_inlet_reference_c':t_design+float(cfg['collector_inlet_offset_k']),
      'note':'Лише початкова оцінка; потужність колектора перераховується від T бака в динамічній перевірці.'}


def stage28_collector_specific_w_m2(g, t_a, t_i, cp, threshold):
    # ISO 9806: a1, a2 віднесені до середньої T теплоносія Tm = Ti + dTcol/2.
    dt=t_i+float(cp['fluid_rise_k'])/2.0-t_a
    specific=(float(cp['eta0'])*max(0.0,g)-float(cp['a1_w_m2_k'])*dt
              -float(cp['a2_w_m2_k2'])*dt*dt)
    return max(0.0,specific) if specific>=threshold and g>0 else 0.0


def simulate_stage29_tank(
    combined_input: pd.DataFrame,
    water_volume_m3: float,
    pcm_mass_kg: float,
    cfg: dict,
    collector: dict,
    step_minutes: int,
    max_substep_s: float = 60.0,
    measured_initial_c: float | None = None,
) -> tuple[pd.DataFrame,dict]:
    """Двовузлова ентальпійна модель + геометрично визначені UA + попередній заряд.

    Не має довільного початкового 100 % SOC: за замовчуванням Tвода=Tpcm=Tзовн
    на початку наданого профілю. Відомий виміряний початковий стан — явний сценарій.
    Динамічна теплова потужність: Q_HX <= UA_HX max(Twater - Tair_req,0), де
    Tair_req — T сушіння вдень або нічна уставка камери (п.26) вночі.
    Віддача припиняється за Twater <= Tair_req + мінімальний напір HX.
    SOC завжди відлічується від денної Tcut, тому вночі може бути 0 %, коли бак
    ще здатний підтримувати нижчу нічну температуру.
    UA_HX: пікова потреба / розрахунковий напір; остаточно — наступний етап.
    """
    import math
    import numpy as np
    stage27_validate_design(cfg)
    if not len(combined_input): raise ValueError('Порожній вхідний часовий профіль.')
    if not {'ambient_c','poa_w_m2','thermal_demand_kw','phase'}<=set(combined_input.columns):
        raise ValueError('Не вистачає часових параметрів, виконай п.26.')
    if step_minutes<=0: raise ValueError('Потрібен додатний крок часу.')
    if max_substep_s <=0: raise ValueError('Некоректний підкрок інтегрування.')
    if not np.isfinite(combined_input[['ambient_c','poa_w_m2','thermal_demand_kw']].to_numpy(dtype=float)).all():
        raise ValueError('У погодному/тепловому ряді є NaN або Inf.')
    dry_mask=combined_input['phase'].ne('Попередній заряд')
    if not dry_mask.any(): raise ValueError('У ряді немає інтервалів технологічного циклу.')
    peak_heat=float(combined_input.loc[dry_mask,'thermal_demand_kw'].max())
    geom=stage27_derive_geometry_and_transfer(water_volume_m3,pcm_mass_kg,cfg,peak_heat)
    if geom['tank_internal_volume_m3'] > float(cfg['tank_volume_limit_m3'])+1e-10:
        raise ValueError('Об’єм бака перевищує задану конструктивну межу.')
    tmax=float(cfg['tank_max_c'])
    tcut=geom['tank_cutoff_c']
    init_t = (float(combined_input['ambient_c'].iloc[0]) if measured_initial_c is None
        else float(measured_initial_c))
    if init_t>tmax or init_t< -30:
        raise ValueError('Початкова температура бака поза допустимим діапазоном.')
    tw=init_t
    hp=pcm_specific_enthalpy_kj_kg_stage27(init_t,cfg)*pcm_mass_kg
    tp=init_t if pcm_mass_kg>0 else float('nan')
    cw=(water_volume_m3*float(cfg['water_density_kg_m3'])*float(cfg['water_cp_kj_kg_k']))
    if cw<=0: raise ValueError('Теплоємність води має бути > 0.')
    ha_cut=pcm_specific_enthalpy_kj_kg_stage27(tcut,cfg)
    enom=(cw*(tmax-tcut)+pcm_mass_kg*(pcm_specific_enthalpy_kj_kg_stage27(tmax,cfg)-ha_cut))/3600.0
    if enom<=0: raise ValueError('Номінальна корисна енергоємність має бути >0.')
    def e_kwh(): return (cw*(tw-tcut)+hp-pcm_mass_kg*ha_cut)/3600.0
    start_e=e_kwh()
    dt_total_s=step_minutes*60.0
    count=int(math.ceil(dt_total_s/max_substep_s)); dts=dt_total_s/count
    charge_kwh=delivered_kwh=demand_kwh=loss_kwh=curtailed_kwh=0.0
    charge_pre_kwh=0.0
    balance_peak=0.0
    hx_limited_h=0.0
    has_setpoint='night_setpoint_c' in combined_input.columns
    start_process_e=None
    water_at_process_start=None
    records=[]
    for idx,row in combined_input.iterrows():
        precharge=(row['phase']=='Попередній заряд')
        if not precharge and start_process_e is None:
            start_process_e=e_kwh(); water_at_process_start=tw
        t_a=float(row['ambient_c']); g=float(row['poa_w_m2'])
        demand=float(row['thermal_demand_kw']) if not precharge else 0.0
        # Потрібна T повітря: вночі — уставка п.26, в інших інтервалах — T сушіння.
        t_air=float(cfg['drying_air_c'])
        if has_setpoint and np.isfinite(float(row['night_setpoint_c'])):
            t_air=float(row['night_setpoint_c'])
        tcut_row=t_air+float(cfg['hx_min_approach_k'])
        acc_ch=acc_dlv=acc_los=acc_pcm=acc_cur=0.0
        e_start=e_kwh()
        for _ in range(count):
            ti=tw+float(cfg['collector_inlet_offset_k'])
            qspec=stage28_collector_specific_w_m2(g,t_a,ti,collector,float(cfg['collector_on_w_m2']))
            qcol=qspec*float(collector['gross_area_m2'])*float(cfg['collector_loop_eff'])/1000.0
            qloss=geom['tank_ua_w_k']/1000.0*(tw-t_a)
            if pcm_mass_kg>0:
                ceff=pcm_mass_kg*pcm_effective_cp_stage27(tp,cfg)
                ua=geom['pcm_ua_w_k']/1000.0
                qpcm=(ua*(tw-tp)/(1+ua*dts*(1/cw+1/ceff))) if ua>0 else 0.0
            else:
                qpcm=0.0
            # Обмеження теплообмінника за температурним напором, кВт.
            qhx_max=(geom['hx_ua_w_k']/1000.0*max(0.0,tw-t_air))
            qdeliver=0.0
            if tw>tcut_row+1e-9 and not precharge:
                qdeliver=min(demand,qhx_max,
                    max(0.0,cw*(tw-tcut_row)/dts+qcol-qloss-qpcm))
                if qhx_max<demand-1e-9: hx_limited_h+=dts/3600.0
            # Прийнятна потужність колектора з умови Tmax.
            qaccept=max(0.0,cw*max(0.0,tmax-tw)/dts+qloss+qpcm+qdeliver)
            qcharge=min(qcol,qaccept)
            if qdeliver>0:
                qdeliver=min(qdeliver,max(0.0,cw*max(0.0,tw-tcut_row)/dts+qcharge-qloss-qpcm))
            tw+=(qcharge-qdeliver-qloss-qpcm)*dts/cw
            hp+=qpcm*dts
            if pcm_mass_kg>0: tp=pcm_temperature_from_h_stage27(hp/pcm_mass_kg,cfg)
            acc_ch+=qcharge*dts/3600.0
            acc_dlv+=qdeliver*dts/3600.0
            acc_los+=qloss*dts/3600.0
            acc_pcm+=qpcm*dts/3600.0
            acc_cur+=(qcol-qcharge)*dts/3600.0
        e_end=e_kwh()
        residual=e_end-e_start-acc_ch+acc_dlv+acc_los
        balance_peak=max(balance_peak,abs(residual))
        charge_kwh+=acc_ch
        loss_kwh+=acc_los
        curtailed_kwh+=acc_cur
        if precharge: charge_pre_kwh+=acc_ch
        else:
            delivered_kwh+=acc_dlv
            demand_kwh+=demand*dt_total_s/3600.0
        records.append({'stage29_phase':row['phase'],
            'stage29_water_temp_c':tw,'stage29_pcm_temp_c':tp,
            'stage29_pcm_liquid_pct':100*max(0.,min(1.,(tp-float(cfg['pcm_solidus_c']))/(float(cfg['pcm_liquidus_c'])-float(cfg['pcm_solidus_c'])))) if pcm_mass_kg>0 else 0,
            'stage29_soc_pct':100*float(np.clip(e_end/enom,0.,1.)),
            'stage29_energy_above_cut_kwh':e_end,
            'stage29_collector_charge_kw':acc_ch*3600/dt_total_s,
            'stage29_to_dryer_kw':acc_dlv*3600/dt_total_s,
            'stage29_demand_kw':demand,
            'stage29_required_air_c':t_air,
            'stage29_cutoff_c':tcut_row,
            'stage29_deficit_kw':max(0.,demand-acc_dlv*3600/dt_total_s),
            'stage29_tank_loss_kw':acc_los*3600/dt_total_s,
            'stage29_pcm_transfer_kw':acc_pcm*3600/dt_total_s,
            'stage29_solar_curtailed_kw':acc_cur*3600/dt_total_s,
            'stage29_balance_residual_kwh':residual,
        })
    profile=pd.concat([combined_input.copy(),pd.DataFrame(records,index=combined_input.index)],axis=1)
    main=profile.loc[dry_mask]
    if start_process_e is None: start_process_e=start_e
    if water_at_process_start is None: water_at_process_start=init_t
    result=dict(geom)
    result.update(water_volume_m3=float(water_volume_m3),pcm_mass_kg=float(pcm_mass_kg),
        tank_capacity_kwh=float(enom),initial_temp_c=init_t,
        drying_start_water_temp_c=float(water_at_process_start),
        soc_at_drying_start_pct=100*float(np.clip(start_process_e/enom,0.,1.)),
        initial_energy_above_cut_kwh=float(start_e),
        energy_at_drying_start_above_cut_kwh=float(start_process_e),
        solar_precharge_kwh=charge_pre_kwh,total_collector_charge_kwh=charge_kwh,
        solar_curtailed_kwh=curtailed_kwh,
        heat_required_kwh=demand_kwh,heat_delivered_kwh=delivered_kwh,
        heat_shortfall_kwh=max(0.,demand_kwh-delivered_kwh),
        heat_coverage_pct=100.0 if demand_kwh<1e-9 else 100*delivered_kwh/demand_kwh,
        peak_uncovered_kw=float(main['stage29_deficit_kw'].max()),
        min_soc_pct=float(main['stage29_soc_pct'].min()),
        final_water_c=tw,final_pcm_c=tp,final_energy_above_cut_kwh=e_kwh(),
        energy_balance_residual_kwh=e_kwh()-start_e-charge_kwh+delivered_kwh+loss_kwh,
        max_step_balance_residual_kwh=balance_peak,
        hx_limited_hours=float(hx_limited_h),
        pcm_lumped_validity_warning=bool(geom['pcm_biot']>0.1),
        # Запас на старті НЕ прирівнюється до безкоштовного енергопостачання.
        initial_energy_is_input=measured_initial_c is not None,
    )
    return profile,result


def stage28_auto_size_storage(
    process_input: pd.DataFrame,
    precharge_input: pd.DataFrame,
    cfg: dict,
    collector: dict,
    step_minutes: int,
    safety_factor: float=1.25,
    utilization_factor: float=0.90,
    pcm_shares: tuple=(0.0,0.2,0.4,0.6,0.8),
) -> tuple[pd.DataFrame,dict,pd.DataFrame]:
    """Автоматичний підбір Vвода, mPCM із перевіркою реального (не повного!) SOC0."""
    import numpy as np
    stage27_validate_design(cfg)
    if not 1 <= safety_factor<=5: raise ValueError('Коефіцієнт запасу: 1–5.')
    if not .1<=utilization_factor<=1: raise ValueError('Коеф. використання: 0.1–1.')
    if not 0<float(cfg['water_volume_min_m3'])<float(cfg['tank_volume_limit_m3']):
        raise ValueError('Некоректні граничні об’єми бака.')
    if float(collector.get('gross_area_m2') or 0)<=0: raise ValueError('У п.25 не задано Ag.')
    if not precharge_input.empty and precharge_input.index[-1]>=process_input.index[0]:
        raise ValueError('Період попереднього заряду має завершитися до технологічного циклу.')
    combined=(pd.concat([precharge_input,process_input]) if not precharge_input.empty
              else process_input.copy())
    if not combined.index.is_monotonic_increasing or combined.index.has_duplicates:
        raise ValueError('Часовий ряд містить повторні або неупорядковані інтервали.')
    preliminary=stage28_preliminary_energy_target(process_input,cfg,collector,
        step_minutes,safety_factor,utilization_factor)
    ew,ep=stage27_energy_per_unit_design(cfg)
    target=preliminary['initial_target_kwh']
    rows=[]; qualified=[]
    for share in pcm_shares:
        share=float(share)
        if not 0<=share<1: raise ValueError('Частка PCM має бути в [0,1).')
        best=None
        for factor in (1.0,1.25,1.6,2.1,2.8,3.7,5.0,7.0,10.0):
            capacity=target*factor
            volume=max(float(cfg['water_volume_min_m3']),capacity*(1-share)/ew)
            mass=capacity*share/ep
            geometry=stage27_derive_geometry_and_transfer(volume,mass,cfg,
                float(process_input['thermal_demand_kw'].max()))
            if geometry['tank_internal_volume_m3']>float(cfg['tank_volume_limit_m3']):
                break
            test_profile,sm=simulate_stage29_tank(combined,volume,mass,cfg,collector,step_minutes)
            feasible=sm['heat_shortfall_kwh']<=float(cfg['acceptable_unmet_fraction'])*max(1e-8,sm['heat_required_kwh'])
            best=(volume,mass,sm,test_profile,feasible)
            if feasible: break
        if best is None:
            rows.append(dict(pcm_energy_share_pct=share*100,water_volume_m3=float('nan'),
                pcm_mass_kg=float('nan'),tank_internal_volume_m3=float('nan'),
                nominal_capacity_kwh=float('nan'),heat_shortfall_kwh=float('nan'),
                coverage_pct=float('nan'),solar_precharge_kwh=float('nan'),
                feasible=False,status='Перевищено межу об’єму'))
            continue
        volume,mass,sm,prof,feasible=best
        rows.append(dict(pcm_energy_share_pct=share*100,water_volume_m3=volume,
            pcm_mass_kg=mass,tank_internal_volume_m3=sm['tank_internal_volume_m3'],
            nominal_capacity_kwh=sm['tank_capacity_kwh'],heat_shortfall_kwh=sm['heat_shortfall_kwh'],
            coverage_pct=sm['heat_coverage_pct'],solar_precharge_kwh=sm['solar_precharge_kwh'],
            feasible=feasible,status=('Покрито в межах допуску' if feasible else 'Дефіцит за вхідних обмежень')))
        if share>0 and mass>0 and feasible:
            qualified.append((sm['tank_internal_volume_m3'],volume,mass,sm,prof,share))
    table=pd.DataFrame(rows)
    result=dict(preliminary)
    result.update(variant_count=len(rows),found=bool(qualified),
        recommended=None, recommended_profile=pd.DataFrame(),
        precharge_hours=len(precharge_input)*step_minutes/60.0,
        initial_state_basis=('Зовнішня температура на початку попереднього заряду'
                             if len(precharge_input) else 'Зовнішня температура на початку сушіння'),
        constraints_note=('Без додаткового попереднього заряду модель може не знайти жодної'
            ' конфігурації: об’єм сам по собі не створює початкової теплоти.'),
    )
    chosen_profile=pd.DataFrame()
    if qualified:
        _,vv,mm,summary,chosen_profile,share=min(qualified,key=lambda x:x[0])
        result.update(recommended=dict(summary,pcm_energy_share_pct=share*100),
            recommended_pcm_energy_share_pct=share*100,
            recommended_total_tank_volume_m3=summary['tank_internal_volume_m3'])
    return table,result,chosen_profile



def dataframe_to_csv_bytes(df: pd.DataFrame) -> bytes:
    """Готує CSV у кодуванні UTF-8 з BOM для Excel."""
    return df.reset_index().to_csv(
        index=False
    ).encode("utf-8-sig")


# ============================================================================
# ЕТАПИ 30–46. ТЕПЛООБМІННИК, АЕРОДИНАМІКА, ЕЛЕКТРИКА, КЕРУВАННЯ,
# СПРЯЖЕНА МОДЕЛЬ, ПОКАЗНИКИ, ЕКСЕРГІЯ, ОПТИМІЗАЦІЯ, ВАЛІДАЦІЯ
# ============================================================================
# Реєстр припущень. Кожне значення можна змінити у вкладці свого етапу.
# Формат: ключ: (етап, назва, значення, мін., макс., крок, пояснення/походження)
STAGE30_PARAMS = {
    'hx_u': (30, 'Коефіцієнт теплопередачі ребристого HX U, Вт/(м²·К)', 35.0, 5.0, 100.0, 1.0,
             'Припущення в межах 25–50 Вт/(м²·К) для води в ребристих трубах і повітря (Bergman et al. [7], табл. типових U).'),
    'hx_dtw': (30, 'Охолодження води в HX ΔTв, К', 5.0, 1.0, 20.0, 0.5, 'Припущення; визначає витрату води через HX.'),
    'hx_reserve': (30, 'Запас потужності HX, –', 1.15, 1.0, 2.0, 0.05, 'Припущення.'),
    'bulk_ref': (31, 'Насипна густина зерна для товщини шару, кг/м³ (лише пшениця)', 782.46, 300.0, 900.0, 1.0,
                 'Ramaj et al. (2022), cv. Pionier — те саме значення, що контрольне на етапі 24.'),
    'mesh_zeta': (31, 'Опір сітки лотка ζс, –', 2.0, 0.0, 50.0, 0.5, 'Припущення; уточнити за паспортом сітки.'),
    'dp_hx': (31, 'Опір HX по повітрю, Па', 30.0, 0.0, 500.0, 5.0, 'Припущення за розрахункової витрати.'),
    'dp_rec': (31, 'Опір рекуператора, один канал, Па', 60.0, 0.0, 500.0, 5.0, 'Припущення; враховується двічі (два канали).'),
    'duct_len': (31, 'Сумарна довжина повітропроводів, м', 4.0, 0.0, 50.0, 0.5, 'Припущення.'),
    'duct_zeta': (31, 'Сума місцевих опорів повітропроводів Σζ, –', 4.0, 0.0, 50.0, 0.5, 'Припущення.'),
    'duct_vmax': (31, 'Допустима швидкість у повітропроводі, м/с', 4.0, 1.0, 12.0, 0.5, 'Припущення; визначає діаметр.'),
    'dp_reserve': (31, 'Запас за тиском, –', 1.15, 1.0, 2.0, 0.05, 'Припущення.'),
    'fan_eff': (31, 'Повний ККД вентилятора з двигуном, –', 0.35, 0.05, 0.9, 0.05, 'Припущення для малого вентилятора.'),
    'pipe_len': (31, 'Довжина трубопроводів одного контуру, м', 15.0, 1.0, 200.0, 1.0, 'Припущення.'),
    'pipe_zeta': (31, 'Сума місцевих опорів контуру Σζ, –', 15.0, 0.0, 100.0, 1.0, 'Припущення (клапани, відводи).'),
    'pipe_vmax': (31, 'Допустима швидкість води, м/с', 0.8, 0.1, 3.0, 0.1, 'Припущення; визначає діаметр труби.'),
    'dp_col': (31, 'Опір поля колекторів, кПа', 8.0, 0.0, 100.0, 1.0, 'Припущення; уточнити за паспортом.'),
    'dp_hxw': (31, 'Опір HX по воді, кПа', 10.0, 0.0, 100.0, 1.0, 'Припущення; уточнити за паспортом.'),
    'pump_eff': (31, 'Повний ККД насоса, –', 0.20, 0.02, 0.8, 0.02, 'Припущення для малого циркуляційного насоса.'),
    'pv_tilt': (32, 'Нахил ФЕМ, °', 40.0, 0.0, 90.0, 1.0, 'Прийнято як у колектора; можна змінити.'),
    'pv_az': (32, 'Азимут ФЕМ, °', 180.0, 0.0, 360.0, 1.0, '180° — південь.'),
    'pv_gamma': (32, 'Температурний коефіцієнт потужності γ, %/К', -0.35, -0.6, 0.0, 0.01, 'Припущення; узяти з паспорта ФЕМ.'),
    'pv_noct': (32, 'NOCT, °C', 45.0, 30.0, 60.0, 1.0, 'Припущення; узяти з паспорта ФЕМ.'),
    'pv_sys': (32, 'ККД DC-тракту (перетворювач, кабелі, забруднення), –', 0.88, 0.5, 1.0, 0.01, 'Припущення.'),
    'pv_eta': (32, 'ККД ФЕМ за STC, –', 0.20, 0.05, 0.30, 0.01, 'Припущення; потрібен для площі та ексергії.'),
    'pv_module_w': (32, 'Потужність одного ФЕМ, Вт', 100.0, 10.0, 800.0, 10.0, 'Припущення; крок підбору.'),
    'p_ctrl': (33, 'Контролер, датчики, клапани, Вт', 8.0, 0.0, 200.0, 1.0, 'Припущення; споживання постійне.'),
    'bat_eta': (34, 'ККД заряду та ККД розряду АКБ, –', 0.95, 0.5, 1.0, 0.01, 'Припущення (LiFePO₄); застосовується двічі.'),
    'bat_dod': (34, 'Допустима глибина розряду, –', 0.80, 0.1, 1.0, 0.05, 'Припущення.'),
    'bat_c': (34, 'Допустимий струм, C', 0.5, 0.05, 3.0, 0.05, 'Припущення.'),
    'bat_v': (34, 'Напруга шини постійного струму, В', 24.0, 12.0, 400.0, 12.0, 'Припущення.'),
    'bat_autonomy': (34, 'Автономна робота вентилятора й насосів, год', 4.0, 0.0, 48.0, 0.5, 'Припущення; визначає ємність АКБ.'),
    'bat_soc0': (34, 'SOC АКБ на початку ряду, %', 50.0, 0.0, 100.0, 5.0, 'Припущення для початку попереднього заряду.'),
    'ten_lead': (35, 'Випередження підігріву ТЕН, год', 6.0, 0.0, 24.0, 1.0, 'За скільки годин до сушіння дозволено ТЕН.'),
    'ten_soc': (35, 'Мінімальний SOC АКБ для ТЕН, %', 60.0, 0.0, 100.0, 5.0, 'Нижче цієї межі ФЕМ спершу заряджають АКБ, а ТЕН вимкнено.'),
    'full_hyst': (35, 'Повторний пуск колектора після заповнення бака, К нижче Tmax', 3.0, 0.5, 20.0, 0.5, 'Припущення; зменшує роботу насоса, коли бак повний.'),
    'heat_cover': (39, 'Найменше покриття теплової потреби під час підбору бака, %', 99.9, 80.0, 99.9, 0.1, 'Нижче 99,9 % бак менший: паузи не дозволено, але повітря часом на кілька градусів холодніше за задане.'),
    'ten_cover': (39, 'Частка теплоти партії, яку має дати ТЕН за час випередження, –', 1.0, 0.0, 1.0, 0.1, 'Визначає лише потужність ТЕН; енергію обмежують ФЕМ та АКБ.'),
    'design_sun': (39, 'Розрахункова погода: частка фактичного випромінювання, –', 0.5, 0.05, 1.0, 0.05, 'Припущення; за нею підбираються бак, ФЕМ, АКБ і площа колектора. 1,0 — фактична погода.'),
    'cloud': (39, 'Похмурий сценарій: частка фактичного випромінювання, –', 0.25, 0.0, 1.0, 0.05, 'Припущення для перевірки резерву.'),
    'dew_reserve': (36, 'Випередження режиму «Підігрів і провітрювання», К', 2.0, 0.0, 10.0, 0.5, 'Режим вмикається раніше, ніж запас до точки роси впаде до заданого в продукті.'),
    'vent_ach': (36, 'Кратність примусового провітрювання вночі, 1/год', 5.0, 0.0, 200.0, 1.0, 'Припущення.'),
    'vent_w': (36, 'Потужність вентилятора під час провітрювання, Вт', 10.0, 0.0, 200.0, 1.0, 'Припущення.'),
    'hx_nat': (36, 'Частка UA HX без вентилятора, –', 0.10, 0.0, 1.0, 0.05, 'Припущення для природної конвекції.'),
}


def stage30_default_params() -> dict:
    return {k: v[2] for k, v in STAGE30_PARAMS.items()}


def moist_psat(t):
    """Тиск насичення, кПа (формула 9.1)."""
    import math
    return 0.61094 * math.exp(17.625 * t / (t + 243.04))


def moist_w(t, rh_pct, p):
    pv = rh_pct / 100.0 * moist_psat(t)
    return 0.621945 * pv / (p - pv)


def moist_rh(t, w, p):
    return 100.0 * w * p / (0.621945 + w) / moist_psat(t)


def moist_tdp(w, p):
    import math
    g = math.log(max(w, 1e-6) * p / (0.621945 + max(w, 1e-6)) / 0.61094)
    return 243.04 * g / (17.625 - g)


def oswin_water_activity(x_db, t):
    """Обернена формула 13.1: рівноважна відносна вологість повітря над зерном, частка."""
    c1, c2, c3 = MAT['osw']
    base = max(1e-9, c1 + c2 * t)
    r = (max(x_db, 1e-9) / base) ** c3
    return r / (1.0 + r)


def air_exergy_kj_kg(t_c, w, t0_c, w0):
    """Питома фізична й хімічна ексергія вологого повітря, кДж/кг с.п. (без тиску)."""
    import math
    t, t0 = t_c + 273.15, t0_c + 273.15
    a, a0 = 1.0 + 1.608 * w, 1.0 + 1.608 * w0
    return ((1.006 + 1.86 * w) * (t - t0 - t0 * math.log(t / t0))
            + 0.287 * t0 * (a * math.log(a0 / a) + 1.608 * w * math.log(w / w0)))


# ---- Етап 30 ---------------------------------------------------------------
def crossflow_effectiveness(ntu: float, cr: float) -> float:
    """ε–NTU, перехресна течія, обидва потоки не перемішуються."""
    import math
    if ntu <= 0:
        return 0.0
    if cr < 1e-6:
        return 1.0 - math.exp(-ntu)
    return 1.0 - math.exp(ntu ** 0.22 / cr * (math.exp(-cr * ntu ** 0.78) - 1.0))


def stage30_size_heat_exchanger(q_kw, mda, w, t_air_in, t_air_out, t_water_in, p) -> dict:
    """Етап 30: UA, площа та витрата води HX за ε–NTU з перевіркою через LMTD."""
    import math
    if not t_water_in > t_air_out > t_air_in:
        raise ValueError('HX: потрібно Tводи > Tпов,вих > Tпов,вх.')
    q = q_kw * p['hx_reserve']
    c_air = mda * (1.006 + 1.86 * w)
    c_w = q / p['hx_dtw']
    cmin, cmax = min(c_air, c_w), max(c_air, c_w)
    eps_req = q / (cmin * (t_water_in - t_air_in))
    if eps_req >= 0.98:
        raise ValueError(f'HX неможливий: потрібна ефективність {eps_req:.2f}. Збільш розрахунковий напір HX у п.27 '
                         'або зменш охолодження води ΔTв.')
    lo, hi = 0.0, 50.0
    if crossflow_effectiveness(hi, cmin / cmax) < eps_req:
        raise ValueError('HX: потрібна ефективність недосяжна для перехресної течії.')
    for _ in range(80):
        mid = 0.5 * (lo + hi)
        if crossflow_effectiveness(mid, cmin / cmax) < eps_req:
            lo = mid
        else:
            hi = mid
    ntu = 0.5 * (lo + hi)
    ua = ntu * cmin * 1000.0
    t_air_out_r = t_air_in + q / c_air
    t_w_out = t_water_in - p['hx_dtw']
    d1, d2 = t_water_in - t_air_out_r, t_w_out - t_air_in
    lmtd = (d1 - d2) / math.log(d1 / d2) if abs(d1 - d2) > 1e-9 else d1
    return dict(q_design_kw=q, c_air_kw_k=c_air, c_water_kw_k=c_w, water_kg_s=c_w / 4.186, eps_design=eps_req,
                ntu=ntu, ua_w_k=ua, area_m2=ua / p['hx_u'], lmtd_k=lmtd, lmtd_f=q * 1000.0 / (ua * lmtd),
                t_water_in_c=t_water_in, t_water_out_c=t_w_out, t_air_in_c=t_air_in, t_air_out_c=t_air_out_r)


# ---- Етап 31 ---------------------------------------------------------------
STAGE31_DUCTS_MM = (100, 125, 160, 200, 250, 315, 400, 500, 630)
STAGE31_PIPES_MM = (8, 10, 13, 16, 20, 26, 33, 40, 50)


def friction_factor(re, rel_roughness):
    """Коефіцієнт тертя Дарсі: ламінарний режим або Swamee–Jain."""
    import math
    if re <= 0:
        return 0.0
    if re < 2300:
        return 64.0 / re
    return 0.25 / math.log10(rel_roughness / 3.7 + 5.74 / re ** 0.9) ** 2


def stage31_bed_pressure_gradient(v: float) -> tuple[float, float]:
    """Па/м зернового шару: ASABE D272.3 (пшениця) та Ergun (контроль)."""
    import math
    d272 = 2.70e4 * v * v / math.log(1.0 + 8.77 * v)
    mu, rho, d, e = 1.90e-5, 1.12, 0.00449, 0.421
    ergun = 150 * mu * v * (1 - e) ** 2 / (e ** 3 * d * d) + 1.75 * rho * v * v * (1 - e) / (e ** 3 * d)
    return d272, ergun


def tray_slice_resistance(coverage: float) -> float:
    """ζ перфорованої перешкоди з часткою вільного перерізу f = 1 − φ (Ідельчик)."""
    f = 1.0 - coverage
    return (0.707 * (1.0 - f) ** 0.5 + 1.0 - f) ** 2 / f ** 2


def stage31_aerodynamics(v, area_path, paths, mass_kg, drying_area, trays, t_out, p) -> dict:
    """Етап 31А: повний опір повітряного тракту й потужність єдиного вентилятора на виході."""
    import math
    rho = 1.12
    flow = v * area_path * paths
    layer = mass_kg / (p['bulk_ref'] * drying_area)
    in_series = max(1.0, trays / paths)
    grad, ergun = stage31_bed_pressure_gradient(v)
    dp_bed = grad * layer * in_series
    coverage, bed_name, in_range = None, 'Шар зерна (ASABE D272.3)', v <= 0.203
    if MAT['key'] == 'apple':
        coverage = mass_kg / (MAT['rho'] * MAT['slice_mm'] / 1000.0 * drying_area)
        if coverage > 0.90:
            raise ValueError(f"Яблука не вміщуються на лотки в один шар: скибки займуть {100 * coverage:.0f} % площі, допустимо 90 %. "
                             f"Найбільше завантаження — {0.90 * MAT['rho'] * MAT['slice_mm'] / 1000.0 * drying_area:.1f} кг. Зменш масу або додай лотки.")
        layer = MAT['slice_mm'] / 1000.0
        dp_bed = tray_slice_resistance(coverage) * rho * v * v / 2 * in_series
        grad, ergun, bed_name, in_range = dp_bed / (layer * in_series), float('nan'), 'Лотки зі скибками (Ідельчик)', True
    dp_mesh = p['mesh_zeta'] * rho * v * v / 2 * in_series
    d_need = math.sqrt(4 * flow / (math.pi * p['duct_vmax']))
    d = next((x / 1000 for x in STAGE31_DUCTS_MM if x / 1000 >= d_need - 1e-9), STAGE31_DUCTS_MM[-1] / 1000)
    vd = 4 * flow / (math.pi * d * d)
    f = friction_factor(rho * vd * d / 1.9e-5, 0.00015 / d)
    dp_duct = (f * p['duct_len'] / d + p['duct_zeta']) * rho * vd * vd / 2
    parts = {bed_name: dp_bed, 'Сітки лотків': dp_mesh, 'Теплообмінник': p['dp_hx'],
             'Рекуператор, два канали': 2 * p['dp_rec'], 'Повітропроводи': dp_duct}
    total = sum(parts.values())
    return dict(flow_m3_s=flow, flow_m3_h=flow * 3600, layer_real_m=layer, layers_in_series=in_series, dp_parts_pa=parts,
                dp_total_pa=total, dp_design_pa=total * p['dp_reserve'], bed_grad_pa_m=grad, bed_ergun_pa_m=ergun,
                bed_in_range=in_range, coverage=coverage, duct_d_m=d, duct_v_m_s=vd,
                fan_w=flow * total * p['dp_reserve'] / p['fan_eff'])


def stage31_hydraulics(flow_kg_s, dp_equipment_kpa, p) -> dict:
    """Етап 31Б: діаметр труби, втрати тиску й потужність насоса одного контуру."""
    import math
    rho, mu = 985.0, 5.0e-4
    q = flow_kg_s / rho
    d_need = math.sqrt(4 * q / (math.pi * p['pipe_vmax']))
    d = next((x / 1000 for x in STAGE31_PIPES_MM if x / 1000 >= d_need - 1e-9), STAGE31_PIPES_MM[-1] / 1000)
    vel = 4 * q / (math.pi * d * d)
    re = rho * vel * d / mu
    f = friction_factor(re, 1.5e-6 / d)
    dp = (f * p['pipe_len'] / d + p['pipe_zeta']) * rho * vel * vel / 2 / 1000 + dp_equipment_kpa
    return dict(flow_kg_s=flow_kg_s, flow_l_h=q * 3.6e6, pipe_d_mm=d * 1000, velocity_m_s=vel, reynolds=re,
                dp_kpa=dp, head_m=dp * 1000 / rho / 9.81, pump_w=q * dp * 1000 / p['pump_eff'])


# ---- Етапи 32 і 34 ----------------------------------------------------------
def stage32_pv_specific_power(g_poa, t_amb, p) -> float:
    """кВт на 1 кВт(пік): NOCT-модель температури елемента."""
    if g_poa <= 0:
        return 0.0
    tc = t_amb + (p['pv_noct'] - 20.0) / 800.0 * g_poa
    return max(0.0, g_poa / 1000.0 * (1 + p['pv_gamma'] / 100.0 * (tc - 25.0)) * p['pv_sys'])


def stage34_battery_run(load_kw, pv1_kw, pv_kwp, bat_kwh, dt_h, p) -> dict:
    """Окремий баланс шини постійного струму для підбору ФЕМ та АКБ."""
    emin = bat_kwh * (1 - p['bat_dod'])
    e = max(emin, bat_kwh * p['bat_soc0'] / 100)
    unmet = curtailed = 0.0
    soc = []
    for ld, s in zip(load_kw, pv1_kw):
        net = s * pv_kwp - ld
        if net >= 0:
            ch = min(net, p['bat_c'] * bat_kwh, (bat_kwh - e) / (p['bat_eta'] * dt_h))
            e += ch * p['bat_eta'] * dt_h
            curtailed += (net - ch) * dt_h
        else:
            ds = min(-net, p['bat_c'] * bat_kwh, max(0.0, (e - emin) * p['bat_eta'] / dt_h))
            e -= ds / p['bat_eta'] * dt_h
            unmet += (-net - ds) * dt_h
        soc.append(100 * e / bat_kwh)
    return dict(unmet_kwh=unmet, curtailed_kwh=curtailed, soc=soc, min_soc=min(soc))


STAGE34_BATTERIES_KWH = (0.15, 0.3, 0.6, 1.2, 1.8, 2.4, 3.6, 5.0, 7.5, 10.0, 15.0, 20.0)


def stage34_size_electric(load_kw, pv1_kw, dt_h, critical_w, p) -> dict:
    """АКБ — за автономною роботою; ФЕМ — найменша кількість модулів без дефіциту."""
    need = critical_w / 1000 * p['bat_autonomy'] / (p['bat_dod'] * p['bat_eta'])
    need = max(need, critical_w / 1000 / (p['bat_c'] * p['bat_eta']))
    total = max(1e-9, sum(load_kw) * dt_h)
    bats = [b for b in STAGE34_BATTERIES_KWH if b >= need - 1e-9] or [STAGE34_BATTERIES_KWH[-1]]
    for bat in bats:
        for n in range(1, 61):
            pv = n * p['pv_module_w'] / 1000
            r = stage34_battery_run(load_kw, pv1_kw, pv, bat, dt_h, p)
            if r['unmet_kwh'] <= 0.001 * total:
                return dict(pv_kwp=pv, modules=n, bat_kwh=bat, bat_need_kwh=need, load_kwh=total, found=True, **r)
    return dict(pv_kwp=pv, modules=n, bat_kwh=bat, bat_need_kwh=need, load_kwh=total, found=False, **r)


# ---- Вихідні дані й проєкт ---------------------------------------------------
def flat_plate_h(velocity, length, t_c):
    """h плоскої поверхні, Вт/(м²·К): формули 21.1–21.4."""
    if velocity <= 0:
        return 0.0
    k, nu, pr = 0.0242 + 7.2e-5 * t_c, 1.33e-5 + 9.0e-8 * t_c, 0.71
    re = velocity * length / nu
    nus = (0.664 * re ** 0.5 if re <= 5e5 else 0.037 * re ** 0.8 - 871) * pr ** (1 / 3)
    return nus * k / length


def stage30_collect_base(state, product, mass_kg, step_minutes, params, scale=None) -> dict:
    """Збирає вихідні дані етапів 1–29 для спряженої моделі. scale — множники етапу 42."""
    need = {'stage25_collector_resource_profile': 'п.25', 'stage25_collector_parameters': 'п.25', 'psychro_model': 'п.9',
            'stage26_precharge_profile': 'п.26', 'stage26_load_settings': 'п.26', 'stage27_design_cfg': 'п.27',
            'dryer_geometry': 'п.11', 'construction_thermal_capacity_components': 'п.20',
            'product_heating_summary': 'п.19', 'coupled_drying_summary': 'п.15'}
    miss = sorted({v for k, v in need.items() if k not in state})
    if miss:
        raise ValueError('Спершу виконай етапи: ' + ', '.join(miss) + '.')
    sc = dict(g=1.0, ta=0.0, k=1.0, x0=0.0, eta0=1.0, a1=1.0, ua=1.0, eps=0.0, dp=1.0, latent=1.0)
    sc.update(scale or {})
    main = state['stage25_collector_resource_profile']
    psy = state['psychro_model']
    pre = state['stage26_precharge_profile']
    col = dict(state['stage25_collector_parameters'])
    if float(col.get('gross_area_m2') or 0) <= 0:
        raise ValueError('У п.25 не задано площу колектора.')
    if len(psy) != len(main):
        raise ValueError('Часові ряди п.9 і п.25 мають різну довжину. Перерахуй їх.')

    def pv_poa(frame, fallback):
        same = (abs(params['pv_tilt'] - float(col['tilt_deg'])) < 1e-9 and abs(params['pv_az'] - float(col['azimuth_deg'])) < 1e-9)
        if same or frame.empty:
            return list(fallback)
        return list(calculate_collector_plane_irradiance_stage25(
            frame, float(state['latitude']), float(state['longitude']), params['pv_tilt'], params['pv_az'],
            float(col['ground_albedo']))['collector_poa_global_w_m2'])

    g_main = [float(x) for x in main['collector_poa_global_w_m2']]
    n0 = len(pre)
    if n0:
        need_cols = {'ALLSKY_SFC_SW_DWN', 'ALLSKY_SFC_SW_DNI', 'ALLSKY_SFC_SW_DIFF'}
        if not need_cols <= set(pre.columns):
            raise ValueError('Повтори п.26: профіль попереднього заряду сформовано старою версією програми.')
        pre2 = pre.assign(T2M=pre['ambient_c'])
        g_pre, ta_pre = [float(x) for x in pre['poa_w_m2']], [float(x) for x in pre['ambient_c']]
        g_pv = pv_poa(pre2, g_pre) + pv_poa(main, g_main)
    else:
        g_pre, ta_pre, g_pv = [], [], pv_poa(main, g_main)
    layers = state['construction_thermal_capacity_components']
    layers = layers[layers['include'].fillna(False).astype(bool) & (layers['element_role'] == 'Шар огородження')]
    walls = []
    for name, grp in layers.groupby('assembly', sort=False):
        walls.append(dict(area=float(grp['area_m2'].iloc[0]), delta=(grp['thickness_mm'].astype(float) / 1000).tolist(),
                          lam=grp['thermal_conductivity_w_m_k'].astype(float).tolist(),
                          cap=(grp['mass_kg'].astype(float) * grp['cp_kj_kg_k'].astype(float)).tolist()))
    if not walls:
        raise ValueError('У п.20 немає активних шарів огородження.')
    col['eta0'] = float(col['eta0']) * sc['eta0']
    col['a1_w_m2_k'] = float(col['a1_w_m2_k']) * sc['a1']
    cfg = dict(state['stage27_design_cfg'])
    cfg['pcm_latent_kj_kg'] = float(cfg['pcm_latent_kj_kg']) * sc['latent']
    s15, s19, opt26 = state['coupled_drying_summary'], state['product_heating_summary'], state['stage26_load_settings']
    bal = calculate_mass_balance(mass_kg, float(product['initial_moisture_pct']) + sc['x0'], float(product['final_moisture_pct']))
    day = [m == 'Денний режим' for m in main['operating_mode']]
    return dict(index=list(pre.index) + list(main.index), n0=n0, step_min=int(step_minutes),
        ta=[x + sc['ta'] for x in ta_pre + [float(x) for x in main['T2M']]],
        g=[x * sc['g'] for x in g_pre + g_main], gpv=[x * sc['g'] for x in g_pv],
        w=[0.0] * n0 + [float(x) for x in psy['humidity_ratio_kg_kg']], pk=[101.325] * n0 + [float(x) for x in psy['PS']],
        ws=[0.0] * n0 + [float(x) for x in main['WS10M']], day=[False] * n0 + day,
        col=col, cfg=cfg, walls=walls, geom=dict(state['dryer_geometry']), mass=float(mass_kg),
        md=bal['dry_matter_kg'], x0=bal['initial_dry_basis'], xt=bal['final_dry_basis'], water_kg=bal['water_to_remove_kg'],
        cs=float(s19['dry_matter_cp_kj_kg_k']), cwat=float(s19['water_cp_kj_kg_k']), tg0=float(s19['initial_product_temp_c']),
        tdry=float(product['target_drying_temp_c']), tmin=float(product['working_temp_min_c']),
        tmax_prod=float(product['max_product_temp_c']), dew_margin=float(product['dew_point_margin_c']),
        area_path=float(s15['active_flow_area_per_path_m2']), paths=int(s15['parallel_path_count']),
        zones=int(s15['zone_count']), v=float(state['stage14_air_velocity_m_s']), eps=min(0.95, max(0.0, float(opt26['recup']) + sc['eps'])),
        ach=float(opt26['air_changes']), h_in_night=float(opt26['night_h_inside']), h_out_min=float(opt26['night_h_outside_min']),
        k_scale=sc['k'], ua_scale=sc['ua'], dp_scale=sc['dp'], params=dict(params), **({'mat': dict(MAT)} if MAT['key'] == 'apple' else {}))


def stage39_build_design(b: dict, v=None, tdry=None, eps=None, area=None, vw=0.1, mpcm=0.0, pv_kwp=0.0, bat_kwh=0.0,
                         ten_kw=0.0) -> dict:
    """Проєкт установки: з витрати повітря, T сушіння, площі колектора й бака — усі похідні параметри."""
    p = b['params']
    v = b['v'] if v is None else float(v)
    tdry = b['tdry'] if tdry is None else float(tdry)
    eps = b['eps'] if eps is None else float(eps)
    area = float(b['col']['gross_area_m2']) if area is None else float(area)
    if not 0.15 <= v <= 1.0:
        raise ValueError('Швидкість повітря поза межами моделі 0,15–1,00 м/с.')
    n0 = b['n0']
    active = [i for i in range(n0, len(b['ta'])) if b['day'][i]]
    if not active:
        raise ValueError('У ряді немає денних інтервалів.')
    # Розрахункова точка HX — найхолодніше зовнішнє повітря денного режиму.
    i0 = min(active, key=lambda i: b['ta'][i])
    ta, w, pk = b['ta'][i0], b['w'][i0], b['pk'][i0]
    pv = w * pk / (0.621945 + w)
    mda = (pk - pv) * 1000 / (287.055 * (tdry + 273.15)) * v * b['area_path'] * b['paths']
    c_air = mda * (1.006 + 1.86 * w)
    # Початок сушіння: відпрацьоване повітря охолоджене холодним зерном, рекуперація мінімальна.
    t_rec = ta + eps * max(0.0, min(tdry, max(b['tg0'], ta)) - ta)
    q = c_air * (tdry - t_rec)
    tw_des = tdry + float(b['cfg']['hx_design_approach_k'])
    hx = stage30_size_heat_exchanger(q, mda, w, t_rec, tdry, tw_des, p)
    aero = stage31_aerodynamics(v, b['area_path'], b['paths'], b['mass'], float(b['geom']['total_drying_area_m2']),
                                int(b['geom']['tray_count']), tdry, p)
    aero['fan_w'] *= b['dp_scale']
    rise = max(2.0, float(b['col']['fluid_rise_k']))
    m_col = float(b['col']['eta0']) * 1000.0 * area / (4186.0 * rise)
    cfg = dict(b['cfg'], drying_air_c=tdry)
    cfg['tank_volume_limit_m3'] = max(float(cfg['tank_volume_limit_m3']), 1e-6)
    tank = stage27_derive_geometry_and_transfer(vw, mpcm, cfg, 0.0)
    re = 1.12 * v * 0.00449 / 1.9e-5
    h_p = (2 + 1.1 * re ** 0.6 * 0.71 ** (1 / 3)) * 0.027 / 0.00449
    ua_grain = h_p * 6.0 / 0.00449 * b['mass'] / 1351.4 / 1000.0
    if MAT['key'] == 'apple':
        ua_grain = apple_heat_coefficient(v, tdry) * apple_surface_m2(b['mass']) / 1000.0
    u_ch = aero['flow_m3_s'] / float(b['geom']['gross_flow_area_m2'])
    h_in = max(b['h_in_night'], flat_plate_h(u_ch, float(b['geom']['flow_path_length_m']), tdry))
    return dict(v=v, tdry=tdry, eps=eps, area=area, vw=float(vw), mpcm=float(mpcm), pv_kwp=float(pv_kwp), bat_kwh=float(bat_kwh),
                ten_kw=float(ten_kw), mda=mda, hx=hx, aero=aero, tank=tank, cfg=cfg, m_col=m_col,
                hyd_col=stage31_hydraulics(m_col, p['dp_col'], p), hyd_hx=stage31_hydraulics(hx['water_kg_s'], p['dp_hxw'], p),
                ua_grain=ua_grain, h_in=h_in, tmin=min(b['tmin'], tdry - 2.0))


# ---- Етапи 35–38: спряжена модель ---------------------------------------------
def stage37_wall_step(temps, wall, g_in, t_air, h_out, t_amb, q_extra_kw, dt_s):
    """Неявний Euler для шарів однієї стінки (формули 24.8–24.11), кВт."""
    import numpy as np
    a, dl, lam, cap = wall['area'], wall['delta'], wall['lam'], wall['cap']
    n = len(cap)
    if g_in > 0:
        g_in = 1.0 / (1.0 / (g_in * a) + dl[0] / (2 * lam[0] * a)) / 1000.0
    g_out = 1.0 / (dl[-1] / (2 * lam[-1] * a) + 1.0 / (h_out * a)) / 1000.0
    m = np.zeros((n, n))
    r = np.zeros(n)
    for j in range(n):
        m[j, j] += cap[j] / dt_s
        r[j] += cap[j] / dt_s * temps[j]
        if j:
            g = 1.0 / (dl[j - 1] / (2 * lam[j - 1] * a) + dl[j] / (2 * lam[j] * a)) / 1000.0
            m[j, j] += g
            m[j - 1, j - 1] += g
            m[j, j - 1] -= g
            m[j - 1, j] -= g
    m[0, 0] += g_in
    r[0] += g_in * t_air + q_extra_kw
    m[-1, -1] += g_out
    r[-1] += g_out * t_amb
    new = np.linalg.solve(m, r).tolist()
    return new, g_in * (t_air - new[0]), g_out * (new[-1] - t_amb)


def pcm_entropy_kj_kg_k(t_c, cfg):
    """Ентропія PCM відносно T початку плавлення."""
    import math
    ts, tl = cfg['pcm_solidus_c'] + 273.15, cfg['pcm_liquidus_c'] + 273.15
    cs, cl = cfg['pcm_cp_solid_kj_kg_k'], cfg['pcm_cp_liquid_kj_kg_k']
    cm = 0.5 * (cs + cl) + cfg['pcm_latent_kj_kg'] / (tl - ts)
    t = t_c + 273.15
    if t <= ts:
        return cs * math.log(t / ts)
    if t < tl:
        return cm * math.log(t / ts)
    return cm * math.log(tl / ts) + cl * math.log(t / tl)


NIGHT_AUTONOMOUS = 'Підігрів і провітрювання'
NIGHT_MODES = ('Без дії', 'Провітрювання', 'Підігрів', 'Підігрів і провітрювання')


def simulate_dryer_stage38(b: dict, d: dict, night='Провітрювання', allow_night_drying=False, max_substep_s=120.0,
                           exergy=False, reload_h=None, loads=None, max_batch_h=None) -> tuple[pd.DataFrame, dict]:
    """
    Етапи 35–38. Єдина часова модель: колектор, бак із PCM, ТЕН, HX, рекуператор, зерно по зонах,
    огородження, ФЕМ, АКБ та автоматичне керування. На кожному підкроці стан повітря після
    рекуператора, HX, зерна та стінки узгоджується ітераційно (етап 37).

    Режим бака визначає програма за чистим тепловим потоком, а не ручні клапани.
    reload_h — тривалість перезавантаження; якщо задано, партії йдуть одна за одною (цикл завантажень).
    loads — після якого завантаження закінчити розрахунок; None — рахувати весь ряд погоди.
    max_batch_h — припинити розрахунок, коли партія лежить у камері довше за цей час.
    """
    import math
    if night not in NIGHT_MODES:
        raise ValueError('Невідомий нічний режим.')
    p, cfg, col = b['params'], d['cfg'], b['col']
    step_s = b['step_min'] * 60.0
    ns = max(1, int(math.ceil(step_s / max_substep_s)))
    dt = step_s / ns
    dth, dtm = dt / 3600.0, dt / 60.0
    nz, md, cs, cwat = b['zones'], b['md'], b['cs'], b['cwat']
    mdz = md / nz
    x0, xt, n_page = b['x0'], b['xt'], 0.784
    wheat = MAT['key'] == 'wheat'
    tdry, mda, area = d['tdry'], d['mda'], d['area']
    kv = 2.8e-3 * d['v'] ** 0.025 * b['k_scale']
    cw = d['vw'] * cfg['water_density_kg_m3'] * cfg['water_cp_kj_kg_k']
    mp, uap, uat = d['mpcm'], d['tank']['pcm_ua_w_k'] / 1000, d['tank']['tank_ua_w_k'] / 1000
    tmax_t = float(cfg['tank_max_c'])
    ua_hx, c_hxw = d['hx']['ua_w_k'] / 1000 * b['ua_scale'], d['hx']['c_water_kw_k']
    eta0, a1, a2 = float(col['eta0']), float(col['a1_w_m2_k']), float(col['a2_w_m2_k2'])
    q_on, loop_eff = float(cfg['collector_on_w_m2']), float(cfg['collector_loop_eff'])
    cp_col = d['m_col'] * 4186.0 / area
    cap_b, emin = d['bat_kwh'], d['bat_kwh'] * (1 - p['bat_dod'])
    e_b = max(emin, cap_b * p['bat_soc0'] / 100)
    kw_fan, kw_pc, kw_ph, kw_ct = (d['aero']['fan_w'] / 1000, d['hyd_col']['pump_w'] / 1000, d['hyd_hx']['pump_w'] / 1000, p['p_ctrl'] / 1000)
    lead = int(p['ten_lead'] * 60 / b['step_min'])
    n, n0 = len(b['ta']), b['n0']
    tw = tp = b['ta'][0]
    hp = pcm_specific_enthalpy_kj_kg_stage27(tp, cfg) * mp
    x = [x0] * nz
    tg = [b['tg0']] * nz
    walls = [[b['ta'][n0]] * len(w['cap']) for w in b['walls']]
    t_cut = tdry + float(cfg['hx_min_approach_k'])
    h_cut = pcm_specific_enthalpy_kj_kg_stage27(t_cut, cfg)
    e_nom = (cw * (tmax_t - t_cut) + mp * (pcm_specific_enthalpy_kj_kg_stage27(tmax_t, cfg) - h_cut)) / 3600

    # Нічна камера: теплообмін зерна з повітрям з обох боків шару та аналогія Льюїса.
    g_gr = b['h_in_night'] / 1000 * 2 * float(b['geom']['total_drying_area_m2'])
    m_ch = 1.2 * float(b['geom']['chamber_volume_m3'])

    def chamber_w(w_grain, ach_):
        num = g_gr / 1.006 * w_grain + m_ch * ach_ / 3600 * wa
        den = g_gr / 1.006 + m_ch * ach_ / 3600
        w_ = num / den
        for _k in range(3):
            n_, d_ = num, den
            for wl, ts in zip(b['walls'], walls):
                ws_ = moist_w(ts[0], 100.0, pk)
                if w_ > ws_:
                    n_ += b['h_in_night'] / 1006 * wl['area'] * ws_
                    d_ += b['h_in_night'] / 1006 * wl['area']
            w_ = n_ / d_
        return w_

    def u_tank():
        return (cw * (tw - t_cut) + hp - mp * h_cut) / 3600

    def h_grain():
        return sum(mdz * (cs + xx * cwat) * tt for xx, tt in zip(x, tg)) / 3600

    def u_wall():
        return sum(c * t for w, ts in zip(b['walls'], walls) for c, t in zip(w['cap'], ts)) / 3600

    E = dict.fromkeys(('g_col', 'g_pv', 'col_gross', 'col_avail', 'col', 'ten', 'hx', 'hx_need', 'tank_loss', 'wall_in', 'wall_out', 'rec',
                       'air_in', 'air_out', 'vent', 'evap', 'grain_abs', 'pv', 'pv_curt', 'load', 'unmet', 'fan', 'pump_c', 'pump_h', 'ctrl',
                       'bat_loss', 'cond_h', 'night_hx', 'wall_lat',
                       'use_col', 'use_water', 'use_pcm', 'use_ten', 'use_pv', 'use_bat', 'use_short'), 0.0)
    X = dict.fromkeys(('sun_col', 'sun_pv', 'col', 'ten_in', 'ten_out', 'tank_d', 'hx_w', 'hx_a', 'rec_h', 'rec_c', 'ch_in', 'ch_out', 'ch_w',
                       'ch_grain', 'ch_wall', 'fan_in', 'fan_out', 'exh', 'evap', 'bat', 'pump'), 0.0)
    Q = {m: dict.fromkeys(('Q2', 'Q4', 'Q5', 'Q6', 'Q9', 'Qабс', 'Qвтр', 'Q2a', 'Wв'), 0.0) for m in ('Заряд', 'Розряд')}
    m_evap = m_cond = m_vent = 0.0
    fan_on = coll_on = heat_on = tank_full = False
    org_col = org_ten = 0.0  # запас теплоти в баку за походженням, кВт·год
    dry_h = wait_h = extrap_h = rec_cond_h = 0.0
    t_exh = None
    start_u = start_tw = start_soc = None
    max_tg, min_margin, max_iter, end_time = -99.0, 99.0, 0, None
    min_margin_t = None
    u0, hg0, uw0, eb0 = u_tank(), h_grain(), u_wall(), e_b
    rows = []
    batches, reload_left, first_i, swap_h, swap_w, wait_cold, wait_el = [], 0.0, None, 0.0, 0.0, 0.0, 0.0
    all_dry = overdue = False
    amb_start = abs(b['tg0'] - b['ta'][n0]) < 0.05
    use_keys = ('use_col', 'use_water', 'use_pcm', 'use_ten', 'use_pv', 'use_bat')
    rv = 0.4615
    ts_sun = 5777.0
    for i in range(n):
        pre = i < n0
        ta, g, gpv, wa, pk = b['ta'][i], b['g'][i], b['gpv'][i], b['w'][i], b['pk'][i]
        if i == n0:
            start_u, start_tw, start_soc = u_tank(), tw, (100 * e_b / cap_b if cap_b > 0 else 0.0)
            hg0, uw0 = h_grain(), u_wall()
        pv_kw = stage32_pv_specific_power(gpv, ta, p) * d['pv_kwp']
        cpa = 1.006 + 1.86 * wa
        h_out = max(b['h_out_min'], flat_plate_h(b['ws'][i], float(b['geom']['chamber_length_m']), ta))
        soon = any((not (j < n0)) and (b['day'][j] or allow_night_drying) for j in range(i, min(n, i + lead + 1)))
        r = dict.fromkeys(('q_col', 'q_hx', 'q_need', 'q_ten', 'q_loss', 'q_rec', 'q_wall', 'q_curt', 'fan', 'load', 'pv', 'unmet', 'pvc', 'evap', 't_in', 't_out',
                           'rh_out', 'dry', 'chg', 'disc', 'net'), 0.0)
        margin_min = float('nan')
        use0, batch0 = [E[k_] for k_ in use_keys], len(batches) + 1
        for _ in range(ns):
            u_before = u_tank()
            # --- доступна електроенергія; пріоритет: контролер → вентилятор → насоси → ТЕН
            dis_max = min(p['bat_c'] * cap_b, max(0.0, (e_b - emin) * p['bat_eta'] / dth)) if cap_b > 0 else 0.0
            left = pv_kw + dis_max - kw_ct
            load = kw_ct
            # --- колектор: ввімкнення за корисною потужністю за поточної T бака
            ti = tw + float(cfg['collector_inlet_offset_k'])
            qs = 0.0
            if g > 0:
                for _k in range(4):
                    dtc = ti + qs / (2 * cp_col) - ta
                    qs = max(0.0, eta0 * g - a1 * dtc - a2 * dtc * dtc)
            tank_full = tw >= tmax_t - 0.05 or (tank_full and tw > tmax_t - p['full_hyst'])
            coll_on = not tank_full and qs >= (q_on if not coll_on else 0.5 * q_on) and qs > 0 and left >= kw_pc
            q_col_gross = qs * area / 1000 if coll_on else 0.0
            # --- чи потрібне сушіння зараз
            xm = sum(x) / nz
            need = (not pre) and xm > xt + 1e-9 and (b['day'][i] or allow_night_drying) and reload_left <= 1e-9
            if not pre:
                reload_left = max(0.0, reload_left - dth)
            q_hx = q_need = q_rec = q_wall_sum = q_out_sum = evap_kg = 0.0
            q6 = q9 = q_prod = q_cond = 0.0
            fan_kw = pump_h = 0.0
            drying = False
            if need:
                te = t_exh if t_exh is not None else max(ta, sum(tg) / nz)
                it = 0
                while True:
                    it += 1
                    tef = te + kw_fan / (mda * cpa)
                    trec = ta + d['eps'] * max(0.0, tef - ta)
                    c_air = mda * cpa
                    cmin, cmax = min(c_air, c_hxw), max(c_air, c_hxw)
                    q_max = crossflow_effectiveness(ua_hx / cmin, cmin / cmax) * cmin * max(0.0, tw - trec)
                    # стінка: теплота відбирається від повітря між HX та зерном
                    t_ch = 0.5 * (tdry + te)
                    wnew, q_wall = [], 0.0
                    for wl, tt in zip(b['walls'], walls):
                        a_, qi, qo = stage37_wall_step(tt, wl, d['h_in'], t_ch, h_out, ta, 0.0, dt)
                        wnew.append((a_, qi, qo))
                        q_wall += qi
                    q_req = max(0.0, c_air * (tdry - trec) + q_wall)
                    qh = min(q_req, q_max)
                    t_in = trec + (qh - q_wall) / c_air
                    if t_in < d['tmin'] - (2.0 if fan_on else 0.0):
                        break
                    # зональний розрахунок зерна
                    t, wz = t_in, wa
                    nx, nt, dm_sum, q_abs, h_vap, exw, exg, exe, extr = [], [], 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, False
                    for z in range(nz):
                        rh = moist_rh(t, wz, pk)
                        extr = extr or (not 20.0 <= rh <= 60.0 if wheat else not apple_in_domain(t, rh, d['v']))
                        rho_ = min(86.8, max(5.7, rh))
                        tq = min(50.0, max(10.0, t))
                        aw = rho_ / 100
                        xeq = (0.129 - 6.46e-4 * tq) * (aw / (1 - aw)) ** (1 / 2.944)
                        k = kv * math.exp(0.059 * tq) * rho_ ** (-0.139)
                        dm = 0.0
                        if not wheat:
                            xeq = equilibrium_moisture_oswin_scalar(min(80.0, max(0.0, t)), max(0.1, min(100.0, rh)))[0]
                            dm = max(0.0, mdz * (x[z] - apple_step(x[z], x0, xeq, min(80.0, max(0.0, t)), rh, d['v'], dtm, b['k_scale'])))
                            # Зовнішній масообмін із поверхні скибок обмежує початок сушіння; T поверхні — наприкінці кроку.
                            dm = apple_zone_evaporation(dm, x[z], tg[z], t, wz, pk, d['ua_grain'] / nz, mda, mdz * (cs + x[z] * cwat), dt)
                        elif x[z] > xeq + 1e-9:
                            mr = min(1.0, (x[z] - xeq) / (x0 - xeq))
                            te_ = (-math.log(mr) / k) ** (1 / n_page) if mr < 1.0 else 0.0
                            dm = mdz * (x[z] - xeq - (x0 - xeq) * math.exp(-k * (te_ + dtm) ** n_page))
                            dm = max(0.0, dm)
                        cpz = 1.006 + 1.86 * wz
                        kk = mda * cpz * (1 - math.exp(-d['ua_grain'] / nz / (mda * cpz)))
                        c0 = mdz * (cs + x[z] * cwat)
                        for _s in range(6):
                            mv = dm / dt
                            t1 = (c0 / dt * tg[z] + kk * t - mv * 2501.0) / (c0 / dt + kk - 2.326 * mv)
                            q = kk * (t - t1)
                            w2 = wz + mv / mda
                            t2 = (mda * cpz * t + mv * 1.86 * t1 - q) / (mda * (1.006 + 1.86 * w2))
                            ws2 = moist_w(t2, 99.0, pk)
                            if w2 <= ws2 + 1e-9 or dm <= 0:
                                break
                            dm *= max(0.0, min(0.98, (ws2 - wz) / (w2 - wz)))
                        if exergy:
                            t0k, t1k = ta + 273.15, t1 + 273.15
                            phi0 = max(0.01, moist_rh(ta, wa, pk) / 100)
                            exw += dm * rv * t0k * math.log(max(1e-6, oswin_water_activity(x[z], t1)) / phi0)
                            exg += c0 * ((t1 - tg[z]) - t0k * math.log(t1k / (tg[z] + 273.15)))
                            exe += dm * (2501 - 2.326 * t1) * (1 - t0k / t1k)
                        nx.append(x[z] - dm / mdz)
                        nt.append(t1)
                        dm_sum += dm
                        h_vap += dm * (2501 + 1.86 * t1) / 3600
                        q_abs += q
                        t, wz = t2, w2
                    if abs(t - te) < 0.01 or it >= 30:
                        te = t
                        drying = True
                        break
                    te = 0.5 * te + 0.5 * t if it > 6 else t
                max_iter = max(max_iter, it)
                if drying and left >= kw_fan + kw_ph:
                    fan_on = True
                    fan_kw, pump_h = kw_fan, (kw_ph if qh > 0 else 0.0)
                    q_hx, q_need = qh, q_req
                    t_exh = te
                    cpo = 1.006 + 1.86 * wz
                    tef2 = te + kw_fan / (mda * cpo)
                    q_rec = c_air * (trec - ta)
                    tx = tef2 - q_rec / (mda * cpo)
                    if tx < moist_tdp(wz, pk):
                        rec_cond_h += dth
                    walls = [q_[0] for q_ in wnew]
                    q_wall_sum, q_out_sum = q_wall, sum(q_[2] for q_ in wnew)
                    h_exh = cpo * tx + 2501 * wz
                    E['air_in'] += mda * (cpa * ta + 2501 * wa) * dth
                    E['air_out'] += mda * h_exh * dth
                    E['evap'] += dm_sum * (2501 - 2.326 * sum(nt) / nz) / 3600
                    E['grain_abs'] += q_abs * dth
                    evap_kg = dm_sum
                    q6, q9, q_prod = mda * (cpa * ta + 2501 * wa) * dth, mda * h_exh * dth - h_vap, q_abs * dth
                    if exergy:
                        t0k = ta + 273.15
                        k_ = mda * dth
                        X['hx_w'] += qh * (1 - t0k / (tw + 273.15)) * dth
                        e_rec, e_hx = air_exergy_kj_kg(trec, wa, ta, wa), air_exergy_kj_kg(trec + qh / c_air, wa, ta, wa)
                        e_in, e_o = air_exergy_kj_kg(t_in, wa, ta, wa), air_exergy_kj_kg(te, wz, ta, wa)
                        e_f, e_x = air_exergy_kj_kg(tef2, wz, ta, wa), air_exergy_kj_kg(tx, wz, ta, wa)
                        X['hx_a'] += (e_hx - e_rec) * k_
                        X['ch_wall'] += (e_hx - e_in) * k_
                        X['ch_in'] += e_in * k_
                        X['ch_out'] += e_o * k_
                        X['ch_w'] += exw / 3600
                        X['ch_grain'] += exg / 3600
                        X['evap'] += exe / 3600
                        X['fan_in'] += kw_fan * dth
                        X['fan_out'] += (e_f - e_o) * k_
                        X['rec_h'] += (e_f - e_x) * k_
                        X['rec_c'] += e_rec * k_
                        X['exh'] += e_x * k_
                    x, tg = nx, nt
                    dry_h += dth
                    if first_i is None:
                        first_i = b['index'][i] + pd.Timedelta(seconds=dt * _)
                        first_h = dry_h - dth
                    extrap_h += dth if extr else 0.0
                    max_tg = max(max_tg, max(tg))
                    r['t_in'] += t_in
                    r['t_out'] += te
                    r['rh_out'] += moist_rh(te, wz, pk)
                    r['dry'] += 1
                else:
                    wait_el, wait_cold = (wait_el + dth, wait_cold) if drying else (wait_el, wait_cold + dth)
                    drying = False
                    fan_on = False
                    wait_h += dth
            else:
                fan_on = False
            left -= fan_kw + pump_h
            load += fan_kw + pump_h
            vent_kw = 0.0
            if not pre and not drying:
                # --- етап 36: зерно, повітря й стінка камери без сушіння
                t_exh = None
                tm = sum(tg) / nz
                xm = sum(x) / nz
                wg = moist_w(tm, 100 * min(0.95, oswin_water_activity(xm, tm)), pk)
                wc = chamber_w(wg, b['ach'])
                tdp = moist_tdp(wc, pk)
                margin = min(ts[0] for ts in walls) - tdp
                if margin < min_margin:
                    min_margin, min_margin_t = margin, b['index'][i]
                margin_min = margin if margin_min != margin_min else min(margin_min, margin)
                need_m = b['dew_margin'] + (p.get('dew_reserve', 2.0) if night == NIGHT_AUTONOMOUS else 0.0)
                act = margin < need_m or (heat_on and margin < need_m + 1.0)
                heat_on = act
                ach, qn = b['ach'], 0.0
                if act and 'ровітрювання' in night and wa < wc and left >= p['vent_w'] / 1000 + (kw_ph if 'Підігрів' in night else 0.0):
                    ach = max(ach, p['vent_ach'])
                    vent_kw = p['vent_w'] / 1000
                if act and 'Підігрів' in night and left - vent_kw >= kw_ph:
                    qn = min(p['hx_nat'] * ua_hx * max(0.0, tw - tm), 2.0)  # кВт
                    pump_h = kw_ph if qn > 0 else 0.0
                    load += pump_h
                    left -= pump_h
                left -= vent_kw
                load += vent_kw
                # Яблука наприкінці сушіння мають малу теплоємність, тому їхню T шукаємо неявно; для зерна досить одного проходу.
                ts_, prev_ = tm, None
                for _k in range(1 if wheat else 30):
                    mv = m_ch * ach / 3600
                    wc = chamber_w(moist_w(ts_, 100 * min(0.95, oswin_water_activity(xm, ts_)), pk), ach)
                    g_w = [b['h_in_night'] / 1000 * wl['area'] for wl in b['walls']]
                    # T повітря камери: зерно, стінки, інфільтрація та HX у квазістаціонарному балансі.
                    tc = ((qn + g_gr * ts_ + sum(g_ * ts[0] for g_, ts in zip(g_w, walls)) + mv * cpa * ta) / (g_gr + sum(g_w) + mv * cpa))
                    me = mv * (wc - wa) * dt
                    wnew, qw, qo_, mc = [], 0.0, 0.0, 0.0
                    for wl, tt in zip(b['walls'], walls):
                        wsurf = moist_w(tt[0], 100.0, pk)
                        c_ = b['h_in_night'] / 1006.0 * wl['area'] * max(0.0, wc - wsurf) * dt
                        a_, qi, qo = stage37_wall_step(tt, wl, b['h_in_night'], tc, h_out, ta, c_ * (2501 - 2.326 * tc) / dt, dt)
                        wnew.append(a_)
                        qw += qi
                        qo_ += qo
                        mc += c_
                    q_wall_sum, q_out_sum = qw, qo_
                    loss_m = me + mc
                    c0 = md * (cs + xm * cwat)
                    q_v = mv * cpa * (tc - ta)
                    t1 = (c0 * tm + (qn - qw - q_v) * dt - loss_m * 2501.0) / (c0 - 2.326 * loss_m)
                    err_ = t1 - ts_
                    if wheat or abs(err_) < 0.002:
                        break
                    slope_ = -1.0 if prev_ is None or abs(ts_ - prev_[0]) < 1e-9 else min(-0.05, (err_ - prev_[1]) / (ts_ - prev_[0]))
                    prev_ = (ts_, err_)
                    ts_ -= err_ / slope_ if _k else -0.5 * err_
                walls = wnew
                E['wall_lat'] += mc * (2501 - 2.326 * tc) / 3600
                tg = [tt + t1 - tm for tt in tg]
                x = [xx - loss_m / md for xx in x]
                m_vent += me
                m_cond += mc
                E['vent'] += q_v * dth + me * (2501 + 1.86 * t1) / 3600
                E['cond_h'] += mc * (2501 + 1.86 * t1) / 3600
                E['night_hx'] += qn * dth
                q9, q_cond = q_v * dth + me * (2501 + 1.86 * t1) / 3600, mc * (2501 + 1.86 * t1) / 3600
                q_prod = (qn - qw - q_v) * dth - (me + mc) * (2501 + 1.86 * t1) / 3600
                q_hx += qn
                q_need += qn
            # --- кінець партії: потрібної вологості досягнуто під час сушіння або нічного провітрювання
            if not pre and sum(x) / nz <= xt + 1e-9:
                now_t = b['index'][i] + pd.Timedelta(seconds=dt * (_ + 1))
                if end_time is None:
                    end_time = now_t
                if reload_h is not None and not all_dry:
                    # партію вивантажено, у камеру завантажено нову
                    if first_i is None:
                        first_i, first_h = (batches[-1]['end'] + pd.Timedelta(hours=float(reload_h)) if batches else b['index'][n0]), dry_h
                    batches.append({'batch': len(batches) + 1, 'start': first_i, 'end': now_t,
                                    'drying_h': dry_h - first_h, 'moisture_wb_pct': 100 * sum(x) / nz / (1 + sum(x) / nz), 'grain_temp_c': sum(tg) / nz,
                                    'spread_wb_pct': 100 * x[-1] / (1 + x[-1]) - 100 * x[0] / (1 + x[0])})
                    all_dry = loads is not None and len(batches) >= loads
                    if not all_dry:
                        h_old, x_old = h_grain(), sum(x) / nz
                        x, tg = [x0] * nz, [ta if amb_start else b['tg0']] * nz
                        swap_h, swap_w = swap_h + h_grain() - h_old, swap_w + md * (x0 - x_old)
                        reload_left, first_i, t_exh, fan_on = float(reload_h), None, None, False
            # --- бак: межа Tmax обмежує прийом теплоти колектора
            qloss = uat * (tw - ta)
            qpcm = 0.0
            if mp > 0:
                ce = mp * pcm_effective_cp_stage27(tp, cfg)
                qpcm = uap * (tw - tp) / (1 + uap * dt * (1 / cw + 1 / ce))
            q_pot = qs * area / 1000 * loop_eff if qs >= q_on else 0.0
            q_avail = q_col_gross * loop_eff
            accept = max(0.0, cw * (tmax_t - tw) / dt + qloss + qpcm + q_hx)
            q_col = min(q_avail, accept)
            frac = q_col / q_avail if q_avail > 0 else 0.0
            pump_c = kw_pc if coll_on and frac > 0 else 0.0
            left -= pump_c
            load += pump_c
            # --- ТЕН: лише коли бак холодніший за потрібний і сушіння триває або скоро почнеться
            q_ten = 0.0
            todo = sum(x) / nz > xt + 1e-9
            if d['ten_kw'] > 0 and todo and soon and tw < tdry + float(cfg['hx_design_approach_k']):
                # Нижче межі заряду ФЕМ спершу заряджають АКБ: без цього ТЕН забирає енергію, потрібну вночі.
                own = left if cap_b > 0 and 100 * e_b / cap_b > p['ten_soc'] else pv_kw - load if cap_b <= 0 else 0.0
                q_ten = min(d['ten_kw'], max(0.0, own), max(0.0, cw * (tmax_t - tw) / dt))
                load += q_ten
            t0k, twk = ta + 273.15, tw + 273.15
            s_old = cw * math.log(twk) + (mp * pcm_entropy_kj_kg_k(tp, cfg) if exergy and mp > 0 else 0.0)
            tw_old = tw
            # --- етап 40: звідки теплота, яку отримало повітря. Спершу поточне надходження в бак, решта — із запасу.
            q_inp = q_col + q_ten
            q_dir = min(q_hx, q_inp)
            dir_col = q_dir * q_col / q_inp if q_inp > 0 else 0.0
            dir_ten = q_dir - dir_col
            q_store = q_hx - q_dir
            org = org_col + org_ten
            ten_part = q_store * (org_ten / org if org > 0 else 0.0)
            out_w, out_p = max(0.0, q_hx + qloss + qpcm - q_inp), max(0.0, -qpcm)
            pcm_part = (q_store - ten_part) * (out_p / (out_w + out_p) if out_w + out_p > 0 else 0.0)
            E['use_col'] += dir_col * dth
            E['use_ten'] += (dir_ten + ten_part) * dth
            E['use_pcm'] += pcm_part * dth
            E['use_water'] += (q_store - ten_part - pcm_part) * dth
            keep = max(0.0, 1 - (q_store + max(0.0, qloss)) * dth / org) if org > 0 else 0.0
            org_col, org_ten = org_col * keep + (q_col - dir_col) * dth, org_ten * keep + (q_ten - dir_ten) * dth
            tw += (q_col + q_ten - q_hx - qloss - qpcm) * dt / cw
            hp += qpcm * dt
            if mp > 0:
                tp = pcm_temperature_from_h_stage27(hp / mp, cfg)
            # --- шина постійного струму й АКБ
            net = pv_kw - load
            short = curt = 0.0
            if net >= 0:
                ch = min(net, p['bat_c'] * cap_b, max(0.0, (cap_b - e_b) / (p['bat_eta'] * dth))) if cap_b > 0 else 0.0
                e_b += ch * p['bat_eta'] * dth
                E['bat_loss'] += ch * (1 - p['bat_eta']) * dth
                curt = net - ch
            else:
                ds = min(-net, dis_max)
                e_b -= ds / p['bat_eta'] * dth
                E['bat_loss'] += ds * (1 / p['bat_eta'] - 1) * dth
                short = -net - ds
            if load > 0:
                aux = (load - q_ten) * dth / load  # ТЕН показано окремо, як джерело теплоти
                E['use_pv'] += aux * min(pv_kw, load)
                E['use_bat'] += aux * max(0.0, load - pv_kw - short)
                E['use_short'] += aux * short
            du = u_tank() - u_before
            mode = 'Заряд' if du > 0 else 'Розряд'
            if not pre:
                qq = Q[mode]
                qq['Q2'] += q_col * dth
                qq['Q2a'] += max(q_avail, q_pot) * dth
                qq['Q5'] += q_ten * dth
                qq['Q4'] += abs(du)
                qq['Qвтр'] += (qloss + q_wall_sum) * dth + q_cond
                qq['Q6'] += q6
                qq['Q9'] += q9
                qq['Qабс'] += q_prod
                qq['Wв'] += fan_kw * dth
            for k_, v_ in (('g_col', g * area / 1000), ('g_pv', gpv * d['pv_kwp'] / p['pv_eta'] / 1000), ('col_gross', q_col_gross * frac), ('col_avail', max(q_avail, q_pot)),
                           ('col', q_col), ('ten', q_ten), ('hx', q_hx), ('hx_need', q_need), ('tank_loss', qloss), ('wall_in', q_wall_sum),
                           ('wall_out', q_out_sum), ('rec', q_rec), ('pv', pv_kw), ('pv_curt', curt), ('load', load), ('unmet', short),
                           ('fan', fan_kw + vent_kw), ('pump_c', pump_c), ('pump_h', pump_h), ('ctrl', kw_ct)):
                E[k_] += v_ * dth
            if exergy:
                psi = 1 - 4 / 3 * t0k / ts_sun + (t0k / ts_sun) ** 4 / 3
                X['sun_col'] += g * area / 1000 * psi * dth
                X['sun_pv'] += gpv * d['pv_kwp'] / p['pv_eta'] / 1000 * psi * dth
                X['col'] += q_col_gross * frac * (1 - t0k / (ti + qs / (2 * cp_col) + 273.15)) * dth
                X['ten_in'] += q_ten * dth
                X['ten_out'] += q_ten * (1 - t0k / twk) * dth
                s_new = cw * math.log(tw + 273.15) + (mp * pcm_entropy_kj_kg_k(tp, cfg) if mp > 0 else 0.0)
                X['tank_d'] += du - t0k * (s_new - s_old) / 3600
                X['pump'] += (pump_c + pump_h) * dth
                if not drying and q_hx > 0:
                    X['hx_w'] += q_hx * (1 - t0k / twk) * dth
            m_evap += evap_kg
            for k_, v_ in (('q_col', q_col), ('q_hx', q_hx), ('q_need', q_need), ('q_ten', q_ten), ('q_loss', qloss), ('q_rec', q_rec), ('q_wall', q_wall_sum),
                           ('q_curt', max(q_avail, q_pot) - q_col), ('fan', fan_kw + vent_kw), ('load', load), ('pv', pv_kw), ('unmet', short), ('pvc', curt)):
                r[k_] += v_ / ns
            r['evap'] += evap_kg
            r['chg'] += (q_col + q_ten > 1e-6) / ns
            r['disc'] += (q_hx > 1e-6) / ns
            r['net'] += du
        k_ = max(1, r['dry'])
        xs = sum(x) / nz
        mode = ('Заряд і розряд' if r['chg'] > 0.5 and r['disc'] > 0.5 else 'Заряд' if r['chg'] > 0.5 else 'Розряд' if r['disc'] > 0.5 else 'Очікування')
        rows.append({'phase': 'Попередній заряд' if pre else 'Робочий цикл', 'storage_mode': mode,
            'net_storage': 'накопичення' if r['net'] > 1e-6 else 'віддача' if r['net'] < -1e-6 else 'без змін',
            'fan_on': r['dry'] > 0, 'collector_to_tank_kw': r['q_col'], 'tank_to_air_kw': r['q_hx'], 'heat_required_kw': r['q_need'],
            'heater_kw': r['q_ten'], 'tank_loss_kw': r['q_loss'], 'recuperated_kw': r['q_rec'], 'chamber_wall_kw': r['q_wall'],
            'collector_curtailed_kw': r['q_curt'], 'water_temp_c': tw, 'pcm_temp_c': tp if mp > 0 else float('nan'),
            'tank_soc_pct': 100 * min(1.0, max(0.0, u_tank() / e_nom)) if e_nom > 0 else float('nan'),
            'air_in_c': r['t_in'] / k_ if r['dry'] else float('nan'), 'air_out_c': r['t_out'] / k_ if r['dry'] else float('nan'),
            'air_out_rh_pct': r['rh_out'] / k_ if r['dry'] else float('nan'),
            'grain_temp_c': sum(tg) / nz if not pre else float('nan'), 'moisture_wb_pct': 100 * xs / (1 + xs) if not pre else float('nan'),
            'moisture_first_wb_pct': 100 * x[0] / (1 + x[0]) if not pre else float('nan'),
            'moisture_last_wb_pct': 100 * x[-1] / (1 + x[-1]) if not pre else float('nan'),
            'evaporated_kg': r['evap'], 'wall_surface_c': min(ts[0] for ts in walls) if not pre else float('nan'), 'dew_margin_k': margin_min,
            'pv_kw': r['pv'], 'electric_load_kw': r['load'], 'fan_kw': r['fan'], 'pv_curtailed_kw': r['pvc'], 'electric_unmet_kw': r['unmet'],
            'battery_soc_pct': 100 * e_b / cap_b if cap_b > 0 else 0.0})
        if reload_h is not None:
            rows[-1].update({'batch': 0 if pre else batch0, 'day_mode': bool(b['day'][i]), 'reload_h_left': reload_left, 'dry_share': r['dry'] / ns}, **{k_ + '_kwh': E[k_] - v_ for k_, v_ in zip(use_keys, use0)})
        if all_dry:
            break
        if max_batch_h is not None and not pre:
            loaded = batches[-1]['end'] + pd.Timedelta(hours=float(reload_h or 0.0)) if batches else b['index'][n0]
            if (b['index'][i] + pd.Timedelta(seconds=step_s) - loaded).total_seconds() / 3600 > max_batch_h + 1e-9:
                overdue = True
                break
    prof = pd.DataFrame(rows, index=pd.DatetimeIndex(b['index'][:len(rows)], name='time_local'))
    wb = [100 * xx / (1 + xx) for xx in x]
    dur = prof[prof['fan_on']]
    spread = float((dur['moisture_last_wb_pct'] - dur['moisture_first_wb_pct']).iloc[-1]) if len(dur) else float('nan')
    done = end_time is not None
    # Баланси: бак, повітря із зерном та стінкою, стінка, шина постійного струму.
    fan_main = kw_fan * dry_h
    res_tank = (u_tank() - u0) - (E['col'] + E['ten'] - E['hx'] - E['tank_loss'])
    res_ch = (h_grain() - hg0) - (E['hx'] + fan_main + E['air_in'] - E['air_out'] - E['wall_in'] - E['vent'] - E['cond_h']) - swap_h
    res_wall = (u_wall() - uw0) - (E['wall_in'] + E['wall_lat'] - E['wall_out'])
    res_el = E['pv'] + E['unmet'] - E['pv_curt'] - E['load'] - E['bat_loss'] - (e_b - eb0)
    res_water = md * (x0 - sum(x) / nz) + swap_w - m_evap - m_vent - m_cond
    s = dict(energy=E, exergy=X, patent=Q, finished=done, end_time=str(end_time) if done else '', drying_hours=dry_h, waiting_hours=wait_h,
        water_evaporated_kg=m_evap, final_moisture_wb_pct=sum(wb) / nz, moisture_spread_pct=spread,
        max_grain_temp_c=max_tg if dry_h > 0 else float('nan'), min_dew_margin_k=min_margin, min_dew_margin_time=str(min_margin_t),
        condensate_kg=m_cond, night_vent_water_kg=m_vent, heat_shortfall_kwh=max(0.0, E['hx_need'] - E['hx']),
        heat_coverage_pct=100 * E['hx'] / E['hx_need'] if E['hx_need'] > 1e-9 else 100.0, electric_unmet_kwh=E['unmet'],
        page_extrapolation_pct=100 * extrap_h / dry_h if dry_h > 0 else 0.0, recuperator_condensation_h=rec_cond_h, max_coupling_iterations=max_iter,
        water_temp_start_c=start_tw, tank_energy_start_kwh=start_u, tank_soc_start_pct=100 * min(1.0, max(0.0, start_u / e_nom)) if e_nom > 0 else 0.0,
        battery_soc_start_pct=start_soc, final_water_c=tw, tank_capacity_kwh=e_nom, tank_change_kwh=u_tank() - u0, battery_change_kwh=e_b - eb0,
        min_battery_soc_pct=float(prof['battery_soc_pct'].min()), residual_tank_kwh=res_tank, residual_chamber_kwh=res_ch,
        residual_wall_kwh=res_wall, residual_electric_kwh=res_el, residual_water_kg=res_water, substep_s=dt, all_loads_dry=all_dry, **({'overdue': overdue} if max_batch_h is not None else {}))
    if reload_h is not None:
        s.update(batches=pd.DataFrame(batches, columns=['batch', 'start', 'end', 'drying_h', 'moisture_wb_pct', 'grain_temp_c', 'spread_wb_pct']), wait_cold_h=wait_cold, wait_power_h=wait_el)
    return prof, s


# ---- Етап 39: автоматичний підбір ----------------------------------------------
STAGE39_TANKS_L = (30, 50, 80, 100, 120, 150, 200, 250, 300, 400, 500, 750, 1000, 1500, 2000)
STAGE39_HEATERS_KW = (0.1, 0.15, 0.2, 0.25, 0.3, 0.4, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.5, 6.0)


STAGE39_CAPACITIES_KWH = (0.25, 0.5, 0.75, 1.0, 1.5, 2.0, 2.5, 3.0, 4.0, 5.0, 6.5, 8.0, 10.0, 13.0, 16.0, 20.0, 26.0, 33.0, 40.0)


def stage39_feasible(s, delta) -> bool:
    return bool(s['finished'] and s['waiting_hours'] <= 1e-9 and s['heat_shortfall_kwh'] <= delta * max(1e-9, s['energy']['hx_need']))


def stage39_size_tank(b, share, substep=300.0, night='Провітрювання', cap_from=0.0, allow_night_drying=False, **kw):
    """Найменша енергоємність бака, за якої сушіння не переривається; ТЕН і межі електрики вимкнено."""
    tdry = b['tdry'] if kw.get('tdry') is None else kw['tdry']
    cfg = dict(b['cfg'], drying_air_c=tdry)
    if cfg['tank_max_c'] <= tdry + cfg['hx_min_approach_k']:
        return None
    ew, ep = stage27_energy_per_unit_design(cfg)
    f = b['params']['design_sun']
    c = dict(b, g=[x * f for x in b['g']], gpv=[x * f for x in b['gpv']])
    worst, worse = float('inf'), 0
    for cap in (x for x in STAGE39_CAPACITIES_KWH if x >= cap_from - 1e-9):
        vw = max(float(cfg['water_volume_min_m3']), cap * (1 - share) / ew)
        mp = cap * share / ep
        d = stage39_build_design(b, vw=vw, mpcm=mp, pv_kwp=1000.0, bat_kwh=1000.0, **kw)
        if d['tank']['tank_internal_volume_m3'] > float(cfg['tank_volume_limit_m3']):
            return None
        prof, s = simulate_dryer_stage38(c, d, night=night, allow_night_drying=allow_night_drying, max_substep_s=substep)
        if stage39_feasible(s, max(float(cfg['acceptable_unmet_fraction']), 1 - b['params'].get('heat_cover', 99.9) / 100)):
            d['cap_kwh'] = cap
            return d, prof, s
        # Більший бак лише холодніший: далі шукати немає сенсу.
        score = s['waiting_hours'] + s['heat_shortfall_kwh']
        worse = worse + 1 if score > worst + 1e-9 else 0
        worst = min(worst, score)
        if worse >= 4:
            return None
    return None


def stage39_complete_design(b, d, substep=120.0, night='Провітрювання', allow_night_drying=False, cycle=None):
    """Додає ФЕМ, АКБ і ТЕН до теплового проєкту та повторює повний розрахунок. cycle = (погода, перезавантаження, кількість завантажень)."""
    p = b['params']
    free = dict(d, pv_kwp=1000.0, bat_kwh=1000.0, ten_kw=0.0)
    prof, s0 = simulate_dryer_stage38(b, free, night=night, allow_night_drying=allow_night_drying, max_substep_s=substep)
    pv1 = [stage32_pv_specific_power(g * p['design_sun'], t, p) for g, t in zip(b['gpv'], b['ta'])]
    crit = d['aero']['fan_w'] + d['hyd_col']['pump_w'] + d['hyd_hx']['pump_w'] + p['p_ctrl']
    el = stage34_size_electric(prof['electric_load_kw'].tolist(), pv1, b['step_min'] / 60, crit, p)
    # ТЕН: передати потрібну партії теплоту за час випередження.
    need = p['ten_cover'] * s0['energy']['hx_need'] / max(1.0, p['ten_lead'])
    d = dict(d, pv_kwp=el['pv_kwp'], bat_kwh=el['bat_kwh'], electric=el, ten_need_kw=need)
    d['ten_kw'] = stage39_heater(b, d)
    if night == NIGHT_AUTONOMOUS:
        d = stage39_autonomous(b, d, night, allow_night_drying, cycle)
    return d


def stage39_heater(b, d) -> float:
    """ТЕН: не більший, ніж потрібно партії, і не більший за потужність ФЕМ (формули 39.2–39.3); АКБ береже енергію для ночі."""
    supply = d['pv_kwp']
    want = next((x for x in STAGE39_HEATERS_KW if x >= d['ten_need_kw']), STAGE39_HEATERS_KW[-1])
    return min(want, max([x for x in STAGE39_HEATERS_KW if x <= supply + 1e-9] or [STAGE39_HEATERS_KW[0]]))


def stage39_autonomous(b, d, night, allow_night_drying=False, cycle=None) -> dict:
    """Автономність без мережі: найменші АКБ і ФЕМ, за яких до висихання всіх завантажень вистачає електроенергії
    на автоматику й нічний режим, а запас до точки роси не менший за заданий, навіть за похмурої погоди."""
    p = b['params']
    more, reload_h, loads = cycle or ((lambda days: b), 0.5, 1)

    def trial(bat, n):
        q = dict(d, bat_kwh=bat, pv_kwp=n * p['pv_module_w'] / 1000)
        q['ten_kw'] = stage39_heater(b, q)
        for sun in sorted({p['cloud'], 0.5, 1.0}):
            s = loads_run(more, q, reload_h, loads, night, allow_night_drying, sun)[2]
            if s['electric_unmet_kwh'] > 0.001 * s['energy']['load'] or s['condensate_kg'] > 1e-6 or not s['min_dew_margin_k'] >= b['dew_margin'] - 0.1:
                return None
        return q
    n0_, top = max(1, round(d['pv_kwp'] * 1000 / p['pv_module_w'])), 10
    for bat in (x for x in STAGE34_BATTERIES_KWH if d['bat_kwh'] <= x <= 5.0):
        if trial(bat, max(n0_, top)) is None:
            continue
        for n in range(n0_, max(n0_, top) + 1):
            q = trial(bat, n)
            if q is not None:
                return dict(q, autonomous=True)
    return dict(d, autonomous=False)


def stage39_reserve_check(b, d, night='Провітрювання', allow_night_drying=False) -> tuple[pd.DataFrame, float | None]:
    """Похмурий сценарій: те саме обладнання без ТЕН і з ТЕН; потужність ФЕМ, за якої ТЕН забезпечує партію."""
    f = b['params']['cloud']
    c = dict(b, g=[x * f for x in b['g']], gpv=[x * f for x in b['gpv']])
    run = lambda bb, dd: simulate_dryer_stage38(bb, dd, night=night, allow_night_drying=allow_night_drying)[1]
    rows = []
    for name, bb, dd in (('Фактична погода', b, d), (f'Похмуро ({100 * f:.0f} % випромінювання), без ТЕН', c, dict(d, ten_kw=0.0)),
                         (f'Похмуро ({100 * f:.0f} % випромінювання), з ТЕН', c, d)):
        rows.append((name, dd['pv_kwp'], run(bb, dd)))
    enough = None
    for pv in (0.2, 0.3, 0.5, 0.75, 1.0, 1.5, 2.0, 3.0, 4.0, 6.0, 8.0, 10.0, 15.0, 20.0):
        if pv <= d['pv_kwp']:
            continue
        s = run(c, dict(d, pv_kwp=pv, ten_kw=stage39_heater(c, dict(d, pv_kwp=pv))))
        if s['finished'] and s['waiting_hours'] <= 1e-9:
            enough = pv
            rows.append((f'Похмуро, з ТЕН і ФЕМ {pv:g} кВт', pv, s))
            break
    return pd.DataFrame([{'Сценарій': n, 'ФЕМ, кВт': pv, 'Партію висушено': 'так' if s['finished'] else 'НІ', 'Сушіння, год': s['drying_hours'],
        'Очікування нагріву, год': s['waiting_hours'], 'Запас до точки роси, К': s['min_dew_margin_k'], 'Конденсат, г': 1000 * s['condensate_kg'],
        'Бракує електроенергії, кВт·год': s['electric_unmet_kwh'], 'Кінцева вологість, % w.b.': s['final_moisture_wb_pct'], 'Теплота колектора, кВт·год': s['energy']['col'],
        'Теплота ТЕН, кВт·год': s['energy']['ten'], 'T води на початку, °C': s['water_temp_start_c']} for n, pv, s in rows]), enough


def stage39_equipment_table(b, d) -> pd.DataFrame:
    p, t = b['params'], d['tank']
    tank_l = next((x for x in STAGE39_TANKS_L if x >= t['tank_internal_volume_m3'] * 1000), t['tank_internal_volume_m3'] * 1000)
    i_max = max(d['pv_kwp'], (d['aero']['fan_w'] / 1000 + d['ten_kw'] + d['hyd_col']['pump_w'] / 1000 + d['hyd_hx']['pump_w'] / 1000)) * 1000 / p['bat_v']
    rows = [
        ('Водяний сонячний колектор (3)', 'Площа', d['area'], 'м²', 'Кількість і паспорт вибраної моделі'),
        ('Тепловий акумулятор (4)', 'Внутрішній об’єм: розрахунковий / найближчий більший', f"{t['tank_internal_volume_m3']*1000:.0f} / {tank_l:.0f}", 'л', 'Вода + модулі PCM + вільний об’єм'),
        ('Тепловий акумулятор (4)', 'Вода', d['vw'] * 1000, 'л', ''),
        ('Фазозмінний матеріал (4)', 'Маса', d['mpcm'], 'кг', f"T плавлення {d['cfg']['pcm_solidus_c']:.0f}–{d['cfg']['pcm_liquidus_c']:.0f} °C"),
        ('Теплообмінник (14)', 'UA', d['hx']['ua_w_k'], 'Вт/К', f"Площа ребристої поверхні ≈ {d['hx']['area_m2']:.1f} м²"),
        ('Вентилятор (6)', 'Витрата', d['aero']['flow_m3_h'], 'м³/год', ''),
        ('Вентилятор (6)', 'Повний тиск із запасом', d['aero']['dp_design_pa'], 'Па', ''),
        ('Вентилятор (6)', 'Електрична потужність', d['aero']['fan_w'], 'Вт', ''),
        ('Рекуператор (11)', 'Ефективність', 100 * d['eps'], '%', 'За явною теплотою'),
        ('Насос колекторного контуру', 'Витрата', d['hyd_col']['flow_l_h'], 'л/год', f"Напір {d['hyd_col']['head_m']:.1f} м; труба DN ≥ {d['hyd_col']['pipe_d_mm']:.0f} мм"),
        ('Насос контуру HX', 'Витрата', d['hyd_hx']['flow_l_h'], 'л/год', f"Напір {d['hyd_hx']['head_m']:.1f} м; труба DN ≥ {d['hyd_hx']['pipe_d_mm']:.0f} мм"),
        ('Фотоелектричні модулі (5)', 'Потужність', d['pv_kwp'] * 1000, 'Вт', f"{round(d['pv_kwp'] * 1000 / p['pv_module_w'])} шт. по {p['pv_module_w']:.0f} Вт; ≈ {d['pv_kwp'] / p['pv_eta']:.1f} м²"),
        ('Акумуляторна батарея (9)', 'Енергоємність', d['bat_kwh'], 'кВт·год', f"{d['bat_kwh'] * 1000 / p['bat_v']:.0f} А·год за {p['bat_v']:.0f} В"),
        ('Трубчастий електронагрівник (10)', 'Потужність', d['ten_kw'] * 1000, 'Вт', f"Не більше за потужність ФЕМ; щоб гріти всю партію, треба {d['ten_need_kw'] * 1000:.0f} Вт"),
        ('Розподільча коробка (13)', 'Розрахунковий струм шини', i_max, 'А', f"За {p['bat_v']:.0f} В"),
    ]
    out = pd.DataFrame(rows, columns=['Елемент (позиція на фіг. 1)', 'Параметр', 'Значення', 'Одиниця', 'Примітка'])
    out['Значення'] = [x if isinstance(x, str) else f'{x:.3g}' if abs(x) < 10 else f'{x:.0f}' for x in out['Значення']]
    return out


def stage39_checks(b, d, s) -> pd.DataFrame:
    g = b['geom']
    rows = [
        ('Кінцева вологість досягнута', s['finished'], f"{s['final_moisture_wb_pct']:.2f} % w.b."),
        ('Сушіння без пауз через нестачу теплоти', s['waiting_hours'] < 1e-9, f"очікування {s['waiting_hours']:.2f} год"),
        (f"Покриття теплової потреби ≥ {b['params'].get('heat_cover', 99.9):g} %".replace('.', ','), s['heat_coverage_pct'] >= b['params'].get('heat_cover', 99.9) - 1e-9, f"{s['heat_coverage_pct']:.2f} %"),
        ('Електроспоживання покрито ФЕМ та АКБ', s['electric_unmet_kwh'] <= 0.001 * max(1e-9, s['energy']['load']), f"дефіцит {s['electric_unmet_kwh']:.3f} кВт·год"),
        ('Температура продукту не вища за допустиму', not s['max_grain_temp_c'] > b['tmax_prod'], f"{s['max_grain_temp_c']:.1f} °C за межі {b['tmax_prod']:.0f} °C"),
        ('Немає конденсації на стінках камери', s['condensate_kg'] <= 1e-6, f"найменший запас {s['min_dew_margin_k']:.1f} К, конденсат {s['condensate_kg']*1000:.1f} г"),
        (f"Нерівномірність вологості між першим і останнім шаром ≤ {MAT['spread']:.0f} % w.b.", s['moisture_spread_pct'] <= MAT['spread'], f"{s['moisture_spread_pct']:.2f} % w.b."),
        (('Опір шару в області ASABE D272.3 (v ≤ 0,203 м/с)', d['aero']['bed_in_range'], f"v = {d['v']:.2f} м/с") if MAT['key'] == 'wheat' else
         ('Скибки лежать в один шар (не більше 90 % площі лотка)', d['aero']['coverage'] <= 0.90, f"{100 * d['aero']['coverage']:.0f} % площі")),
        ('Лотки вміщуються в камеру', bool(g['tray_fits_in_plan'] and g['stack_fits_height']), ''),
        ('Бак у межах допустимого об’єму', d['tank']['tank_internal_volume_m3'] <= float(b['cfg']['tank_volume_limit_m3']), f"{d['tank']['tank_internal_volume_m3']:.3f} м³"),
        ('PCM однорідний за температурою (Bi ≤ 0,1)', d['mpcm'] <= 0 or d['tank']['pcm_biot'] <= 0.1, f"Bi = {d['tank']['pcm_biot']:.1f}"),
        (('RH сушильного агента в області Page (20–60 %)' if MAT['key'] == 'wheat' else 'T, RH, v і товщина в області дослідів Midilli'), s['page_extrapolation_pct'] <= 0, f"екстраполяція {s['page_extrapolation_pct']:.0f} % часу"),
    ]
    return pd.DataFrame([(a, 'так' if ok else 'НІ', c) for a, ok, c in rows], columns=['Перевірка', 'Виконано', 'Значення'])


# ---- Етапи 40–41 ---------------------------------------------------------------
def stage40_indicators(b, d, s) -> pd.DataFrame:
    e, hfg = s['energy'], 2501 - 2.326 * min(45.0, d['tdry'])
    m = max(1e-9, s['water_evaporated_kg'])
    use = m * hfg / 3600
    el = e['fan'] + e['pump_c'] + e['pump_h'] + e['ctrl']
    spent = e['hx'] + el
    pct = lambda a, c: 100 * a / c if c > 1e-9 else float('nan')
    active_area = float(b['geom']['total_drying_area_m2'])
    rows = [
        ('Тривалість активного сушіння', s['drying_hours'], 'год'),
        ('Видалено води', s['water_evaporated_kg'], 'кг'),
        ('Питома продуктивність за вологою', s['water_evaporated_kg'] / max(1e-9, s['drying_hours']) / active_area, 'кг/(м²·год)'),
        ('Продуктивність за сирим продуктом', b['mass'] / max(1e-9, s['drying_hours']), 'кг/год'),
        ('Теплота, передана сушильному агенту', e['hx'], 'кВт·год'),
        ('Теплота, повернута рекуператором', e['rec'], 'кВт·год'),
        ('Електроенергія допоміжного обладнання', el, 'кВт·год'),
        ('Питомі витрати теплоти', e['hx'] / m, 'кВт·год/кг води'),
        ('Питомі витрати енергії разом (SEC)', spent / m, 'кВт·год/кг води'),
        ('Питоме вологовидалення (SMER)', m / max(1e-9, spent), 'кг води/(кВт·год)'),
        ('ККД сушіння (теплота випаровування / витрачена енергія)', pct(use, spent), '%'),
        ('Частка рекуперації в нагріванні повітря', pct(e['rec'], e['rec'] + e['hx']), '%'),
        ('ККД колектора за весь ряд (з використаної теплоти)', pct(e['col_gross'], e['g_col']), '%'),
        ('Невикористана теплота колектора', pct(e['col_avail'] - e['col'], e['col_avail']), '%'),
        ('Тепловтрати бака від отриманої теплоти', pct(e['tank_loss'], e['col'] + e['ten']), '%'),
        ('Невикористана електроенергія ФЕМ', pct(e['pv_curt'], e['pv']), '%'),
        ('Частка сонячної теплоти (решта — ТЕН від ФЕМ/АКБ)', pct(e['col'], e['col'] + e['ten']), '%'),
        ('Частка енергії із зовнішньої мережі', 0.0, '%'),
        ('Незабезпечена електрична потреба', s['electric_unmet_kwh'], 'кВт·год'),
        ('Загальний ККД (випаровування / сонячна енергія на колекторі та ФЕМ)', pct(use, e['g_col'] + e['g_pv']), '%'),
    ]
    return pd.DataFrame(rows, columns=['Показник', 'Значення', 'Одиниця'])


def stage40_sources(s) -> pd.DataFrame:
    """Частка кожного джерела в енергії, використаній на сушіння партії (формули 40.5–40.6)."""
    e = s['energy']
    rows = [('Колектор напряму', 'Теплота', e['use_col']), ('Вода бака', 'Теплота', e['use_water']), ('PCM бака', 'Теплота', e['use_pcm']),
            ('ТЕН', 'Теплота', e['use_ten']), ('Рекуператор', 'Теплота', e['rec']),
            ('ФЕМ напряму', 'Електроенергія', e['use_pv']), ('АКБ', 'Електроенергія', e['use_bat'])]
    t = pd.DataFrame([(n, k, max(0.0, x)) for n, k, x in rows], columns=['Джерело', 'Вид енергії', 'Енергія, кВт·год'])
    v = t['Енергія, кВт·год']
    t['Частка всієї енергії, %'] = 100 * v / max(1e-9, v.sum())
    t['Частка у своєму виді, %'] = 100 * v / v.groupby(t['Вид енергії']).transform('sum').clip(lower=1e-9)
    return t


def stage40_source_scenarios(b, d, s, pv_enough, night='Провітрювання', allow_night_drying=False) -> pd.DataFrame:
    """Ті самі частки за фактичної погоди та за похмурих сценаріїв етапу 39."""
    f = b['params']['cloud']
    c = dict(b, g=[x * f for x in b['g']], gpv=[x * f for x in b['gpv']])
    cases = [('Фактична погода', s)]
    for name, dd in ((f'Похмуро ({100 * f:.0f} % випромінювання)', d), (f'Похмуро, ФЕМ {pv_enough or 0:g} кВт'.replace('.', ','), dict(d, pv_kwp=pv_enough, ten_kw=stage39_heater(c, dict(d, pv_kwp=pv_enough or 0.0))))):
        if dd['pv_kwp'] is not None:
            cases.append((name, simulate_dryer_stage38(c, dd, night=night, allow_night_drying=allow_night_drying)[1]))
    parts = []
    for name, q in cases:
        t = stage40_sources(q)
        t.insert(0, 'Сценарій', name)
        t['Партію висушено'] = 'так' if q['finished'] else 'НІ'
        parts.append(t)
    return pd.concat(parts, ignore_index=True)


def stage40_sources_chart(t: pd.DataFrame):
    """Гістограма часток джерел енергії."""
    import altair as alt
    q = pd.DataFrame({'src': t['Джерело'], 'kind': t['Вид енергії'], 'kwh': t['Енергія, кВт·год'], 'pct': t['Частка всієї енергії, %']})
    q['label'] = ['<0,1 %' if p < 0.05 and e > 0.0005 else f'{p:.1f} %'.replace('.', ',') for p, e in zip(q['pct'], q['kwh'])]
    base = alt.Chart(q).encode(
        x=alt.X('src:N', sort=None, title=None, axis=alt.Axis(labelAngle=0, labelExpr="split(datum.label, ' ')", labelLimit=130, labelOverlap=False, ticks=False)),
        y=alt.Y('pct:Q', title='Частка використаної енергії, %', scale=alt.Scale(domain=[0, max(10.0, 1.12 * float(q['pct'].max()))])))
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
        color=alt.Color('kind:N', title=None, scale=alt.Scale(domain=['Теплота', 'Електроенергія'], range=['#f47230', '#257de0']), legend=alt.Legend(orient='top')),
        tooltip=[alt.Tooltip('src:N', title='Джерело'), alt.Tooltip('kwh:Q', title='кВт·год', format='.3f'), alt.Tooltip('pct:Q', title='Частка, %', format='.1f')])
    return (bars + base.mark_text(dy=-10, fontSize=15, fontWeight='bold', color='#808080').encode(text='label:N')).properties(height=360)


# ---- Час на задану кількість завантажень (доповнення до етапу 38) ---------------

def cycle_extend_base(b, days, latitude, longitude, day_start, day_end, hourly=None) -> dict:
    """Додає до ряду погоди наступні доби NASA POWER (або з готових погодинних даних hourly); самі дані етапів 8–25 не змінюються."""
    step = pd.Timedelta(minutes=b['step_min'])
    start = b['index'][-1] + step
    end = start + pd.Timedelta(days=int(days))
    idx = pd.date_range(start=start, end=end, freq=step, inclusive='left')
    if hourly is None:
        back = pd.Timedelta(hours=float(day_start.tail_h)) if isinstance(day_start, SunDay) else pd.Timedelta(0)
        hourly = fetch_nasa_power(float(latitude), float(longitude), (start - back).isoformat(), end.isoformat(), str(start.tz))[0]
    line = pd.DataFrame({'operating_mode': day_names(day_flags(idx, hourly, day_start, day_end)),
                         'elapsed_hours': (idx - b['index'][b['n0']]).total_seconds() / 3600.0}, index=idx)
    air = calculate_psychrometric_state(build_10min_weather(hourly, line))
    col, p = b['col'], b['params']

    def plane(tilt, azimuth):
        return [float(x) for x in calculate_collector_plane_irradiance_stage25(
            air, float(latitude), float(longitude), float(tilt), float(azimuth), float(col['ground_albedo']))['collector_poa_global_w_m2'].clip(lower=0)]

    g = plane(col['tilt_deg'], col['azimuth_deg'])
    gpv = g if abs(p['pv_tilt'] - float(col['tilt_deg'])) < 1e-9 and abs(p['pv_az'] - float(col['azimuth_deg'])) < 1e-9 else plane(p['pv_tilt'], p['pv_az'])
    more = dict(index=list(idx), ta=[float(x) for x in air['T2M']], g=g, gpv=gpv, w=[float(x) for x in air['humidity_ratio_kg_kg']],
                pk=[float(x) for x in air['PS']], ws=[float(x) for x in air['WS10M']], day=[m == 'Денний режим' for m in line['operating_mode']])
    if any(x != x for k in ('ta', 'g', 'gpv', 'w', 'pk', 'ws') for x in more[k]):
        raise RuntimeError('NASA POWER ще не має повних даних за наступні доби. Обери ранішу дату початку у вкладці 2.')
    return dict(b, **{k: list(b[k]) + v for k, v in more.items()})


def loads_weather(b, latitude, longitude, day_start, day_end):
    """Повертає функцію: кількість додаткових діб → вихідні дані з довшим рядом погоди."""
    cache = {0: b}

    def more(days):
        if days not in cache:
            cache[days] = cycle_extend_base(b, days, latitude, longitude, day_start, day_end)
        return cache[days]
    return more


def loads_run(more, d, reload_h, loads, night, clock, sun=1.0) -> tuple[dict, pd.DataFrame, dict]:
    """Рахує, доки не висохнуть усі завантаження; ряд погоди подовжується, лише коли його не вистачає."""
    out = None
    for days in (0, 2, 5, LOADS_MAX_DAYS) if sun == 1.0 else (LOADS_MAX_DAYS, 5, 2, 0):
        try:
            c = more(days)
        except RuntimeError:
            if sun == 1.0:
                break
            continue
        if sun != 1.0:
            c = dict(c, g=[x * sun for x in c['g']], gpv=[x * sun for x in c['gpv']])
        out = (c, *simulate_dryer_stage38(c, d, night=night, allow_night_drying=clock, reload_h=reload_h, loads=loads))
        if out[2]['all_loads_dry'] or sun != 1.0:
            break
    return out


def loads_hours(b, s) -> float:
    """Формула 38.6: від початку процесу до кінця сушіння останнього завантаження, год."""
    return (s['batches']['end'].iloc[-1] - b['index'][b['n0']]).total_seconds() / 3600 if s['all_loads_dry'] else float('nan')


def loads_time(b, d, more, reload_h, loads, night, clock) -> tuple[pd.DataFrame, dict]:
    """Час на всі завантаження за фактичної, вдвічі слабшої та похмурої погоди."""
    cloud, rows, info = b['params']['cloud'], [], {}
    for name, sun in [('Фактична погода', 1.0)] + [(f'{100 * f:.0f} % сонця', f) for f in sorted({0.5, cloud}, reverse=True) if f < 1.0]:
        c, _, s = loads_run(more, d, reload_h, loads, night, clock, sun)
        h, q = loads_hours(c, s), s['batches']
        row = {'Погода': name, 'Час на всі завантаження, год': h, 'Готово': q['end'].iloc[-1].strftime('%d.%m %H:%M') if s['all_loads_dry'] else f'не висохло за {(len(c["index"]) - c["n0"]) * c["step_min"] / 1440:.1f} доби'}
        for k in range(loads if loads <= 6 else 0):
            row[f'Завантаження {k + 1}: готове'] = q['end'].iloc[k].strftime('%d.%m %H:%M') if k < len(q) else '—'
        row.update({'Чисте сушіння, год': s['drying_hours'], 'Запас до точки роси, К': s['min_dew_margin_k'] if s['min_dew_margin_k'] < 99 else float('nan'), 'Конденсат, г': 1000 * s['condensate_kg'], 'Бракує електроенергії, кВт·год': s['electric_unmet_kwh']})
        rows.append(row)
        if sun == 1.0:
            info = dict(loads=int(loads), reload_h=float(reload_h), hours=h, dry=bool(s['all_loads_dry']), ready=row['Готово'], drying_h=float(s['drying_hours']))
        info['safe'] = info.get('safe', True) and s['condensate_kg'] <= 1e-6 and s['electric_unmet_kwh'] <= 0.001 * s['energy']['load']
    return pd.DataFrame(rows), info


def loads_add_summary(table, info) -> pd.DataFrame:
    """Дописує час на всі завантаження у підсумок етапу 46."""
    top = pd.DataFrame([('Завантаження', 'Кількість завантажень', str(info['loads'])),
                        ('Завантаження', 'Час до висихання всіх завантажень, год', f"{info['hours']:.1f}" if info['dry'] else '—'), ('Завантаження', 'Готово', info['ready'])], columns=table.columns)
    return pd.concat([top, table[table['Група'] != 'Завантаження']], ignore_index=True)


# ---- Чи завантажувати партію: прогноз на найближчі доби та перевірка за минулі роки (формула 38.7) ----
PLAN_ROW_KEYS = ('index', 'ta', 'g', 'gpv', 'w', 'pk', 'ws', 'day')


def plan_weather(b, first, days, latitude, longitude, day_start, day_end, hourly=None) -> dict:
    """Окремий ряд погоди на days діб від моменту first; обладнання й продукт беруться з b."""
    step = pd.Timedelta(minutes=b['step_min'])
    q = dict(b, index=[first - step], n0=0, **{k: [] for k in PLAN_ROW_KEYS[1:]})
    q = cycle_extend_base(q, days, latitude, longitude, day_start, day_end, hourly)
    q['index'] = q['index'][1:]
    return q


def plan_window(q, i, b) -> dict:
    """Розрахунок зі стартом на кроці i: перед ним такий самий попередній заряд бака, як на етапі 26."""
    n0 = b['n0']
    c = dict(q, n0=n0, **{k: q[k][i - n0:] for k in PLAN_ROW_KEYS})
    for k, v in (('w', 0.0), ('pk', 101.325), ('ws', 0.0), ('day', False)):
        c[k] = [v] * n0 + c[k][n0:]
    c['tg0'] = c['ta'][n0] if abs(b['tg0'] - b['ta'][n0]) < 0.05 else b['tg0']
    return c


def plan_loads(q, d, b, first, last, reload_h, night, clock, limit_h, most=None) -> list:
    """
    Формула 38.7. Партію завантажують, лише якщо вона висохне не пізніше ніж за limit_h годин.
    Якщо ні, камера стоїть порожня, а рішення повторюють наступного ранку в той самий час.
    ok: True — завантажувати, False — чекати, None — ряду погоди не вистачає.
    """
    idx, out, start, dried = pd.DatetimeIndex(q['index']), [], first, 0
    gap = pd.Timedelta(hours=float(reload_h))
    while start <= last:
        i = int(idx.searchsorted(start))
        if i >= len(idx):
            break
        s = simulate_dryer_stage38(plan_window(q, i, b), d, night=night, allow_night_drying=clock, max_substep_s=300.0, reload_h=reload_h,
                                   loads=most - dried if most else None, max_batch_h=limit_h)[1]
        t = idx[i]
        for end in s['batches']['end']:
            if t > last:
                break
            out.append(dict(load=t, ready=end, hours=(end - t).total_seconds() / 3600, ok=True))
            t, dried = end + gap, dried + 1
        if t > last or (most and dried >= most):
            break
        out.append(dict(load=t, ready=pd.NaT, hours=float('nan'), ok=False if s['overdue'] else None))
        if not s['overdue']:
            break
        start = t.normalize() + (first - first.normalize())
        while start <= t:
            start += pd.Timedelta(days=1)
    return out


def plan_sun(q, t) -> float:
    """Опромінення колектора від моменту t до кінця наступної доби, кВт·год/м²."""
    idx = pd.DatetimeIndex(q['index'])
    a, z = idx.searchsorted(t), idx.searchsorted(t.normalize() + pd.Timedelta(days=2))
    return sum(q['g'][a:z]) * q['step_min'] / 60000


def advice_make(b, d, hourly, first, latitude, longitude, day_start, day_end, reload_h, loads, night, clock, limit_h, now) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Порада за прогнозом: скільки партій завантажити з моменту first, а якщо жодної — коли наступна нагода."""
    begin = first - pd.Timedelta(minutes=b['step_min'] * b['n0'])
    days = int((hourly.index[-1] - begin) / pd.Timedelta(days=1))
    if begin < hourly.index[0] or days < 2:
        raise RuntimeError('Прогноз не охоплює цю дату. Обери ближчу дату завантаження.')
    q = plan_weather(b, begin, days, latitude, longitude, day_start, day_end, hourly)
    plan = plan_loads(q, d, b, first, first + pd.Timedelta(days=7), reload_h, night, clock, limit_h, loads)
    now_ok = next((k for k, r in enumerate(plan) if not r['ok']), len(plan))
    rows, n = [], 0
    for r in plan:
        n += bool(r['ok'])
        far = r['load'] >= now.normalize() + pd.Timedelta(days=2)  # точність прогнозу перевірено лише для сьогодні й завтра
        rows.append({'Коли вирішувати': r['load'].strftime('%d.%m %H:%M'), 'Рішення': {True: f'завантажити {n}-у партію', False: 'чекати', None: 'прогнозу не вистачає'}[r['ok']],
                     'Висохне': r['ready'].strftime('%d.%m %H:%M') if r['ok'] else f'довше за {limit_h:.0f} год' if r['ok'] is False else '—', 'Час, год': f"{r['hours']:.1f}" if r['ok'] else '—',
                     'Сонце за 2 доби, кВт·год/м²': plan_sun(q, r['load']), 'Надійність прогнозу': 'орієнтовно, перевір ще раз' if far else 'достатня'})
    sun = pd.Series(q['g'], index=pd.DatetimeIndex(q['index'])).loc[first.normalize():]
    sun = sun.loc[:sun.index[-1].normalize() - pd.Timedelta(seconds=1)]  # лише повні доби
    sun = sun.groupby(sun.index.strftime('%d.%m'), sort=False).sum() * b['step_min'] / 60000
    later = next((r['load'] for r in plan[now_ok:] if r['ok']), None)
    info = dict(now=now_ok, far=bool(first >= now.normalize() + pd.Timedelta(days=2)), loads=int(loads), first=first.strftime('%d.%m %H:%M'), limit_h=float(limit_h), unknown=bool(plan and now_ok < len(plan) and plan[now_ok]['ok'] is None),
                ready=plan[now_ok - 1]['ready'].strftime('%d.%m %H:%M') if now_ok else '', later=later.strftime('%d.%m %H:%M') if later is not None else '',
                checked=max((r['load'] for r in plan if r['ok'] is False), default=first).strftime('%d.%m'))
    return pd.DataFrame(rows), pd.DataFrame({'Доба': sun.index, 'Сонце на колектор, кВт·год/м²': sun.values}), info


def season_check(b, d, since, until, clock_time, years, latitude, longitude, day_start, day_end, reload_h, night, clock, limit_h, progress=None) -> tuple[pd.DataFrame, pd.DataFrame, list]:
    """Скільки партій висохло б за той самий період у кожному з минулих років: за правилом 38.7 і без нього. Погоду вважаємо відомою наперед."""
    tz, warm = b['index'][0].tz, pd.Timedelta(minutes=b['step_min'] * b['n0'])
    tail = int(-(-limit_h // 24)) + 1
    rows, parts, skipped, y = [], [], [], pd.Timestamp.now(tz=tz).year
    while len(rows) < years and len(skipped) < 3 and y >= 2001:
        first = pd.Timestamp(datetime(y, since.month, min(since.day, 28) if since.month == 2 else since.day, clock_time.hour, clock_time.minute), tz=tz)
        last = pd.Timestamp(datetime(y + ((until.month, until.day) < (since.month, since.day)), until.month, min(until.day, 28) if until.month == 2 else until.day, 23, 59), tz=tz)
        days = (last.normalize() - first.normalize()).days + 1 + tail
        if first + pd.Timedelta(days=days) > pd.Timestamp.now(tz=tz):
            y -= 1
            continue
        if progress:
            progress(len(rows) / years, f'{y} рік…')
        try:
            q = plan_weather(b, first - warm, days + -(-b['n0'] * b['step_min'] // 1440), latitude, longitude, day_start, day_end)
        except RuntimeError:
            skipped.append(y)
            y -= 1
            continue
        plan = pd.DataFrame(plan_loads(q, d, b, first, last, reload_h, night, clock, limit_h), columns=['load', 'ready', 'hours', 'ok'])
        good = plan[plan['ok'] == True]  # noqa: E712
        c = plan_window(q, b['n0'], b)
        s = simulate_dryer_stage38(c, d, night=night, allow_night_drying=clock, max_substep_s=300.0, reload_h=reload_h)[1]
        t, blind = first, []
        for end in list(s['batches']['end']) + [None]:
            if t > last:
                break
            stop = end if end is not None else c['index'][-1] + pd.Timedelta(minutes=b['step_min'])
            blind.append((stop - t).total_seconds() / 3600)
            t = stop + pd.Timedelta(hours=float(reload_h))
            if end is None:
                break
        rows.append({'Рік': y, 'Партій висушено': len(good), 'Продукту, кг': len(good) * b['mass'], 'Рішень «чекати»': int((plan['ok'] == False).sum()),  # noqa: E712
                     'Типовий час партії, год': float(good['hours'].median()), 'Найдовша партія, год': float(good['hours'].max()),
                     'Без правила: завантажено': len(blind), f'Без правила: сохли довше за {limit_h:.0f} год': sum(h > limit_h for h in blind),
                     'Без правила: найдовша, год': max(blind)})
        parts.append(good.assign(year=y)[['year', 'load', 'ready', 'hours']])
        y -= 1
    return pd.DataFrame(rows), pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(), skipped


def season_chart(t: pd.DataFrame):
    """Кількість висушених партій за роками."""
    import altair as alt
    q = pd.DataFrame({'y': t['Рік'].astype(str), 'n': t['Партій висушено']}).sort_values('y')
    base = alt.Chart(q).encode(x=alt.X('y:N', title=None, axis=alt.Axis(labelAngle=0, ticks=False)), y=alt.Y('n:Q', title='Партій висушено', axis=alt.Axis(tickMinStep=1)),
                               tooltip=[alt.Tooltip('y:N', title='Рік'), alt.Tooltip('n:Q', title='Партій')])
    return (base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, color='#257de0') + base.mark_text(dy=-10, fontSize=14, color='#808080').encode(text='n:Q')).properties(height=280)


# ---- Цикл завантажень: партії одна за одною (доповнення до етапу 38) ---------------
def cycle_size_electric(load_kw, pv1_kw, dt_h, night_kwh, n0, p) -> dict:
    """
    АКБ покриває найбільше навантаження однієї ночі. ФЕМ за робочий період виробляють не менше, ніж споживає сушарка,
    тому початковий заряд АКБ не маскує дефіцит. З придатних пар береться найменша АКБ, з якою ФЕМ не більше
    ніж на чверть перевищують найменшу можливу потужність.
    """
    total, sun = sum(load_kw) * dt_h, sum(pv1_kw[n0:])
    least = max(1, int(-(-sum(load_kw[n0:]) / p['bat_eta'] ** 2 // max(1e-9, sun * p['pv_module_w'] / 1000))))
    need, found = night_kwh / (p['bat_dod'] * p['bat_eta']), []
    for bat in STAGE34_BATTERIES_KWH:
        if bat < need - 1e-9 or max(load_kw) > p['bat_c'] * bat + 1e-9:
            continue
        for n in range(least, 201):
            r = stage34_battery_run(load_kw, pv1_kw, n * p['pv_module_w'] / 1000, bat, dt_h, p)
            if r['unmet_kwh'] <= 0.001 * total:
                found.append(dict(pv_kwp=n * p['pv_module_w'] / 1000, modules=n, bat_kwh=bat, bat_need_kwh=need, load_kwh=total, found=True, **r))
                break
    if not found:
        return dict(pv_kwp=200 * p['pv_module_w'] / 1000, bat_kwh=STAGE34_BATTERIES_KWH[-1], bat_need_kwh=need, load_kwh=total, found=False)
    lim = 1.25 * min(x['pv_kwp'] for x in found) + 1e-9
    return next(x for x in found if x['pv_kwp'] <= lim)


def cycle_run(more, d, reload_h, loads, around_clock=True, size_power=True, night='Провітрювання') -> tuple[dict, dict, pd.DataFrame, dict]:
    """Завантаження йдуть одне за одним. ФЕМ і АКБ за потреби збільшуються за формулами етапу 34 під це навантаження."""
    if size_power:
        c, load, _ = loads_run(more, dict(d, pv_kwp=1000.0, bat_kwh=1000.0, ten_kw=0.0), reload_h, loads, night, around_clock)
        p, m, n0 = c['params'], len(load), c['n0']
        pv1 = [stage32_pv_specific_power(g * p['design_sun'], t, p) for g, t in zip(c['gpv'][:m], c['ta'][:m])]
        dark = pd.Series([not (x or i < n0) for i, x in enumerate(c['day'][:m])], index=load.index)
        nights = (load['electric_load_kw'][dark] * c['step_min'] / 60).groupby((dark != dark.shift()).cumsum()[dark]).sum()
        el = cycle_size_electric(load['electric_load_kw'].tolist(), pv1, c['step_min'] / 60, float(nights.max()) if len(nights) else 0.0, n0, p)
        # Обладнання не може бути меншим за підібране на етапі 39.
        d = dict(d, pv_kwp=max(d['pv_kwp'], el['pv_kwp']), bat_kwh=max(d['bat_kwh'], el['bat_kwh']), electric=el)
        d['ten_kw'] = stage39_heater(c, d)
    c, prof, s = loads_run(more, d, reload_h, loads, night, around_clock)
    if size_power:
        # ТЕН теж бере енергію з АКБ: якщо до ранку її бракує, ємність збільшуємо.
        for bat in (x for x in STAGE34_BATTERIES_KWH if x > d['bat_kwh']):
            if s['electric_unmet_kwh'] <= 0.001 * s['energy']['load']:
                break
            d = dict(d, bat_kwh=bat)
            d['ten_kw'] = stage39_heater(c, d)
            c, prof, s = loads_run(more, d, reload_h, loads, night, around_clock)
    return d, c, prof, s


def cycle_compare(b, d, more, reload_h, loads, factors=(1, 2, 3), night='Провітрювання') -> tuple[pd.DataFrame, dict]:
    """Порівнює роботу лише вдень і цілодобову роботу з різним об’ємом бака."""
    h = b['step_min'] / 60
    plan = [('Лише вдень', d, False, night != NIGHT_AUTONOMOUS), ('Цілодобово, обладнання однієї партії', d, True, False)]
    for f in factors:
        q = d if f == 1 else stage39_build_design(b, v=d['v'], tdry=d['tdry'], eps=d['eps'], area=d['area'], vw=d['vw'] * f, mpcm=d['mpcm'] * f, pv_kwp=d['pv_kwp'], bat_kwh=d['bat_kwh'], ten_kw=d['ten_kw'])
        q = dict(q, ten_need_kw=d['ten_need_kw'])
        plan.append((f"Цілодобово, бак {1000 * q['tank']['tank_internal_volume_m3']:.0f} л", q, True, True))
    rows, cases = [], {}
    for name, q, clock, power in plan:
        q, c, prof, s = cycle_run(more, q, reload_h, loads, clock, power, night)
        w = prof[prof['phase'] == 'Робочий цикл']
        dark = w[~w['day_mode']]
        n = len(s['batches'])
        rows.append({'Варіант': name, 'Завантажень висушено': n, 'Продукту, кг': n * b['mass'], 'Час на всі завантаження, год': loads_hours(c, s),
                     'Готово': s['batches']['end'].iloc[-1].strftime('%d.%m %H:%M') if s['all_loads_dry'] else 'не висохло', 'Сушіння вдень, год': (s['drying_hours'] - dark_hours(prof, b, s)),
                     'Сушіння вночі, год': dark_hours(prof, b, s), 'Пауза: холодний бак, год': s['wait_cold_h'], 'Пауза: бракує струму, год': s['wait_power_h'],
                     'Теплота бака вночі, кВт·год': float(dark['tank_to_air_kw'].sum() * h), 'Найнижча T води, °C': float(w['water_temp_c'].min()),
                     'Бак, л': 1000 * q['tank']['tank_internal_volume_m3'], 'ФЕМ, Вт': 1000 * q['pv_kwp'], 'АКБ, кВт·год': q['bat_kwh']})
        cases[name] = dict(design=q, profile=prof, summary=s)
    return pd.DataFrame(rows), cases


def dark_hours(prof, b, s) -> float:
    """Години сушіння поза денним режимом."""
    return float(prof.loc[(prof['phase'] == 'Робочий цикл') & ~prof['day_mode'].astype(bool), 'dry_share'].sum() * b['step_min'] / 60)


def cycle_batches(prof, s) -> pd.DataFrame:
    """Перелік партій для таблиці."""
    q = s['batches']
    day = prof['day_mode'].astype(bool)
    rows = []
    for _, r in q.iterrows():
        m = (prof.index > r['start'] - (prof.index[1] - prof.index[0])) & (prof.index < r['end'])
        part = prof[m & prof['fan_on']]
        nd = float((~day[part.index]).mean()) if len(part) else 0.0
        rows.append({'Партія': int(r['batch']), 'Початок': r['start'].strftime('%d.%m %H:%M'), 'Кінець': r['end'].strftime('%d.%m %H:%M'),
                     'Сушіння, год': r['drying_h'], 'З паузами, год': (r['end'] - r['start']).total_seconds() / 3600,
                     'Коли': 'вдень' if nd < 0.05 else 'вночі' if nd > 0.95 else 'вдень і вночі',
                     'Кінцева вологість, % w.b.': r['moisture_wb_pct'], 'Різниця шарів, % w.b.': r['spread_wb_pct'], 'T продукту, °C': r['grain_temp_c']})
    return pd.DataFrame(rows)


def cycle_charts(prof, d, b, s) -> dict:
    """Графіки циклу завантажень; ніч затінено."""
    import altair as alt
    w = prof[prof['phase'] == 'Робочий цикл'].copy()
    w.index = w.index.tz_localize(None)
    step = pd.Timedelta(minutes=b['step_min'])
    dark = ~w['day_mode'].astype(bool)
    grp = (dark != dark.shift()).cumsum()
    nights = pd.DataFrame([{'a': g.index[0], 'z': g.index[-1] + step} for _, g in w[dark].groupby(grp[dark])], columns=['a', 'z'])
    dom = [w.index[0].isoformat(), (w.index[-1] + step).isoformat()]
    ax = lambda: alt.X('t:T', title=None, scale=alt.Scale(domain=dom), axis=alt.Axis(format='%d.%m %H:%M', tickCount=8, labelOverlap=True, grid=False))
    shade = alt.Chart(nights).mark_rect(color='#808080', opacity=0.18).encode(x=alt.X('a:T', scale=alt.Scale(domain=dom), title=None), x2='z:T')
    f = w.reset_index(names='t')
    f['t'] += step  # стан наприкінці кроку
    wet = 100 * b['x0'] / (1 + b['x0'])
    ends = s['batches'].copy()
    for c_ in ('start', 'end'):
        ends[c_] = pd.to_datetime(ends[c_]).dt.tz_localize(None)
    done = len(ends) if s['all_loads_dry'] else len(ends) + 1  # останнє завантаження вивантажено, нового немає
    f['batch'] = [min(done, 1 + int((ends['end'] <= x).sum())) for x in f['t']]
    turn = pd.concat([pd.DataFrame({'t': ([w.index[0]] + list(ends['end']))[:done], 'batch': range(1, done + 1), 'moisture_wb_pct': wet}),
                      pd.DataFrame({'t': ends['end'], 'batch': ends['batch'], 'moisture_wb_pct': ends['moisture_wb_pct']})])
    grain = pd.concat([f[['t', 'batch', 'moisture_wb_pct']], turn], ignore_index=True).sort_values(['batch', 't'])
    grain['batch'] = grain['batch'].astype(int)
    when = alt.Tooltip('t:T', title='Час', format='%d.%m %H:%M')
    out = {}
    lim = [min(10.0, float(f['moisture_wb_pct'].min()) - 1), float(f['moisture_wb_pct'].max()) + 1]
    out['moisture'] = (shade + alt.Chart(grain).mark_line(strokeWidth=2, color='#257de0').encode(
        x=ax(), y=alt.Y('moisture_wb_pct:Q', title='Вологість продукту, % w.b.', scale=alt.Scale(domain=lim, nice=False)), detail='batch:N',
        tooltip=[when, alt.Tooltip('batch:Q', title='Партія'), alt.Tooltip('moisture_wb_pct:Q', title='Вологість, %', format='.1f')])).properties(height=240)
    names = {'use_water_kwh': 'Вода бака', 'use_col_kwh': 'Колектор напряму', 'use_pcm_kwh': 'PCM бака', 'use_ten_kwh': 'ТЕН'}
    hr = w[list(names)].clip(lower=0).resample('1h').sum().rename(columns=names)
    long = hr.reset_index(names='t').melt('t', var_name='src', value_name='kwh')
    long['y1'] = long.groupby('t')['kwh'].cumsum()
    long['y0'] = long['y1'] - long['kwh']
    long = long[long['kwh'] > 1e-4].copy()
    long['a'], long['z'] = long['t'] + pd.Timedelta(minutes=4), long['t'] + pd.Timedelta(minutes=56)
    out['heat'] = (shade + alt.Chart(long).mark_rect().encode(
        x=alt.X('a:T', title=None, scale=alt.Scale(domain=dom), axis=alt.Axis(format='%d.%m %H:%M', tickCount=8, labelOverlap=True, grid=False)), x2='z:T',
        y=alt.Y('y0:Q', title='Теплота в повітря, кВт·год за годину'), y2='y1:Q',
        color=alt.Color('src:N', title=None, scale=alt.Scale(domain=list(names.values()), range=['#257de0', '#f47230', '#00b894', '#f2a600']), legend=alt.Legend(orient='top')),
        tooltip=[when, alt.Tooltip('src:N', title='Джерело'), alt.Tooltip('kwh:Q', title='кВт·год', format='.2f')])).properties(height=280)
    lines = f.melt('t', ['water_temp_c', 'pcm_temp_c'], 'kind', 'temp').dropna()
    lines['kind'] = lines['kind'].map({'water_temp_c': 'Вода', 'pcm_temp_c': 'PCM'})
    need = alt.Chart(pd.DataFrame({'y': [d['tdry']], 'txt': [f"повітря для сушіння {d['tdry']:.0f} °C"]}))
    out['tank'] = (shade + alt.Chart(lines).mark_line(strokeWidth=2).encode(
        x=ax(), y=alt.Y('temp:Q', title='Температура бака, °C', scale=alt.Scale(zero=False)),
        color=alt.Color('kind:N', title=None, scale=alt.Scale(domain=['Вода', 'PCM'], range=['#257de0', '#00b894']), legend=alt.Legend(orient='top')),
        tooltip=[when, alt.Tooltip('kind:N', title='Що'), alt.Tooltip('temp:Q', title='°C', format='.1f')])
        + need.mark_rule(strokeDash=[5, 4], color='#808080').encode(y='y:Q')
        + need.mark_text(align='left', dx=4, dy=-7, color='#808080', fontSize=12).encode(x=alt.value(0), y='y:Q', text='txt:N')).properties(height=260)
    out['battery'] = (shade + alt.Chart(f).mark_line(strokeWidth=2, color='#257de0').encode(
        x=ax(), y=alt.Y('battery_soc_pct:Q', title='Заряд АКБ, %', scale=alt.Scale(domain=[0, 100])),
        tooltip=[when, alt.Tooltip('battery_soc_pct:Q', title='SOC, %', format='.0f')])).properties(height=200)
    return out


def cycle_night_text(prof, s, b) -> str:
    """Словами: що робила сушарка першої ночі."""
    w = prof[prof['phase'] == 'Робочий цикл']
    dark = ~w['day_mode'].astype(bool)
    if not dark.any():
        return 'Усі завантаження висохли за денний режим, тому ночі в циклі немає. Щоб побачити роботу вночі, збільш кількість завантажень у вкладці 2.'
    first = w[(dark != dark.shift()).cumsum() == (dark != dark.shift()).cumsum()[dark].iloc[0]]
    h = b['step_min'] / 60
    on = first[first['fan_on']]
    span = f"{first.index[0]:%H:%M}–{first.index[-1] + pd.Timedelta(minutes=b['step_min']):%H:%M}"
    dew = (f"На стінках випало {1000 * s['condensate_kg']:.0f} г конденсату." if s['condensate_kg'] > 5e-4 else f"Конденсату немає, найменший запас до точки роси {s['min_dew_margin_k']:.1f} К.")
    if on.empty:
        why = ('бракує електроенергії для вентилятора, хоча бак гарячий' if s['wait_power_h'] > s['wait_cold_h'] else 'сушіння вночі вимкнено' if s['wait_cold_h'] < 0.05 else 'бак холодний')
        return (f"Перша ніч ({span}): сушарка не сушить — {why}. Вода в баку: увечері {first['water_temp_c'].iloc[0]:.0f} °C, вранці {first['water_temp_c'].iloc[-1]:.0f} °C; "
                f"продукт вранці {first['grain_temp_c'].iloc[-1]:.0f} °C. {dew}")
    src = {n: float(first[k].clip(lower=0).sum()) for n, k in (('вода бака', 'use_water_kwh'), ('PCM', 'use_pcm_kwh'), ('колектор', 'use_col_kwh'), ('ТЕН', 'use_ten_kwh'))}
    tot = max(1e-9, sum(src.values()))
    parts = ', '.join(f'{n} {100 * v / tot:.0f} %' for n, v in src.items() if v / tot >= 0.005)
    last = on.index[-1] + pd.Timedelta(minutes=b['step_min'])
    return (f"Перша ніч ({span}): сушіння йшло {first['dry_share'].sum() * h:.1f} год, востаннє о {last:%H:%M}. Теплота, {tot:.1f} кВт·год: {parts}. "
            f"Вода в баку охолола з {first['water_temp_c'].iloc[0]:.0f} до {first['water_temp_c'].min():.0f} °C, АКБ розрядилася з {first['battery_soc_pct'].iloc[0]:.0f} до {first['battery_soc_pct'].min():.0f} %. {dew}")


def stage40_patent_balance(s) -> pd.DataFrame:
    """Співвідношення узгодження теплових потоків пп. 2–3 формули винаходу (kᵢ = 1)."""
    rows = []
    for mode, q in s['patent'].items():
        if mode == 'Заряд':
            left, right = q['Q2'] + q['Q5'] + q['Q6'] + q['Wв'], q['Q4'] + q['Q9'] + q['Qабс'] + q['Qвтр']
            reserve = q['Q2a'] - q['Q2']
        else:
            left, right = q['Q4'] + q['Q2'] + q['Q5'] + q['Q6'] + q['Wв'], q['Q9'] + q['Qабс'] + q['Qвтр']
            reserve = q['Q2a'] - q['Q2']
        rows.append({'Режим бака': mode, 'Q₂ колектор': q['Q2'], 'Q₄ бак': q['Q4'], 'Q₅ ТЕН': q['Q5'], 'Q₆ з довкілля': q['Q6'],
                     'Вентилятор': q['Wв'], 'Q₉ у довкілля': q['Q9'], 'Qпогл продукт': q['Qабс'], 'Qвтр': q['Qвтр'],
                     'Ліва частина': left, 'Права частина': right, 'Нев’язка': left - right, 'Невикористаний резерв колектора': reserve})
    return pd.DataFrame(rows)


def stage41_exergy_table(s) -> pd.DataFrame:
    """Ексергетичний баланс елементів, кВт·год. Стан навколишнього середовища — поточні T та d зовнішнього повітря."""
    x, e = s['exergy'], s['energy']
    if x['sun_col'] <= 0:
        raise ValueError('Для ексергетичного аналізу потрібен розрахунок з exergy=True.')
    el_out = e['pv'] - e['pv_curt']
    rows = [
        ('Сонячний колектор', x['sun_col'], x['col'], 'сонячне випромінювання → теплота води'),
        ('Бак із PCM і колекторний контур', x['col'] + x['ten_out'] + max(0.0, -x['tank_d']), x['hx_w'] + max(0.0, x['tank_d']), 'теплота (і витрачений запас) → віддача в HX і приріст запасу'),
        ('Трубчастий електронагрівник', x['ten_in'], x['ten_out'], 'електроенергія → теплота'),
        ('Теплообмінник вода–повітря', x['hx_w'], x['hx_a'], 'вода → повітря'),
        ('Рекуператор', x['rec_h'], x['rec_c'], 'відпрацьоване → свіже повітря'),
        ('Огородження камери', x['ch_wall'], 0.0, 'втрати крізь стінки'),
        ('Камера з продуктом', x['ch_in'] + x['ch_w'], x['ch_out'] + x['ch_grain'], 'повітря й волога продукту → відпрацьоване повітря'),
        ('Вентилятор і повітряний тракт', x['fan_in'], x['fan_out'], 'електроенергія → подолання опору'),
        ('Викид відпрацьованого повітря', x['exh'], 0.0, 'втрата з потоком'),
        ('Фотоелектричні модулі', x['sun_pv'], el_out, 'випромінювання → використана електроенергія'),
        ('Акумуляторна батарея', e['bat_loss'], 0.0, 'втрати заряду й розряду'),
        ('Насоси', x['pump'], 0.0, 'електроенергія → тертя'),
        ('Контролер і нічне провітрювання', e['ctrl'] + e['fan'] - x['fan_in'], 0.0, 'електроенергія → теплота'),
    ]
    t = pd.DataFrame(rows, columns=['Елемент', 'Ексергія на вході', 'Ексергія на виході', 'Перетворення'])
    t['Деструкція і втрати'] = t['Ексергія на вході'] - t['Ексергія на виході']
    t['Ексергетичний ККД, %'] = [100 * o / i if i > 1e-9 and o > 0 else float('nan') for i, o in zip(t['Ексергія на вході'], t['Ексергія на виході'])]
    t['Частка деструкції, %'] = 100 * t['Деструкція і втрати'] / t['Деструкція і втрати'].sum()
    return t


def stage41_overall(s) -> dict:
    x = s['exergy']
    sun = x['sun_col'] + x['sun_pv']
    t = stage41_exergy_table(s)
    e = s['energy']
    stored = x['tank_d'] + s['battery_change_kwh'] + x['ch_grain']
    grid = e['unmet']
    residual = sun + x['ch_w'] + grid - float(t['Деструкція і втрати'].sum()) - stored
    return dict(moisture_exergy_kwh=x['ch_w'], stored_exergy_kwh=stored, destroyed_kwh=float(t['Деструкція і втрати'].sum()), residual_kwh=residual,
                solar_exergy_kwh=sun, evaporation_exergy_kwh=x['evap'], overall_pct=100 * x['evap'] / sun if sun > 0 else float('nan'),
                drying_pct=100 * x['evap'] / (x['hx_w'] + x['fan_in']) if x['hx_w'] > 0 else float('nan'))


# ---- Етап 42 --------------------------------------------------------------------
def stage42_optimize(b, share, velocities, temperatures, areas, weights, max_spread=2.0, night='Провітрювання', progress=None) -> tuple[pd.DataFrame, dict | None]:
    """Перебір v, T сушіння та площі колектора; для кожної точки — найменший придатний бак."""
    # Підкрок 300 с: похибка тривалості й теплоти < 1 % (етап 45).
    rows, total, done = [], len(velocities) * len(temperatures) * len(areas), 0
    for tdry in temperatures:
        for v in velocities:
            # Менша площа колектора потребує не меншого бака, тому йдемо від найбільшої площі.
            cap, dead = 0.0, False
            for a in sorted(areas, reverse=True):
                done += 1
                if progress:
                    progress(done / total)
                r = None
                if not dead:
                    try:
                        r = stage39_size_tank(b, share, cap_from=cap, night=night, v=v, tdry=tdry, area=a)
                    except ValueError:
                        r = None
                if r is None:
                    dead = True
                    rows.append(dict(v=v, tdry=tdry, area=a, feasible=False))
                    continue
                d, _, s = r
                cap = d['cap_kwh']
                e, m = s['energy'], s['water_evaporated_kg']
                rows.append(dict(v=v, tdry=tdry, area=a, feasible=True, tank_l=d['tank']['tank_internal_volume_m3'] * 1000, vw=d['vw'], mpcm=d['mpcm'],
                    hours=s['drying_hours'], sec=(e['hx'] + e['load']) / m, spread=s['moisture_spread_pct'], fan_w=d['aero']['fan_w'],
                    tg_max=s['max_grain_temp_c'], uniform=s['moisture_spread_pct'] <= max_spread and s['max_grain_temp_c'] <= b['tmax_prod'] + 1e-9))
    t = pd.DataFrame(rows)
    if 'uniform' not in t or not t['feasible'].any():
        return t, None
    t['uniform'] = t['uniform'].fillna(False).astype(bool)
    pool = t[t['feasible'] & t['uniform']]
    if pool.empty:
        return t, None
    keys = {'sec': 'sec', 'hours': 'hours', 'area': 'area', 'tank_l': 'tank_l'}
    vals = pool[list(keys)].to_numpy(dtype=float)
    pareto = [not any((o <= q + 1e-12).all() and (o < q - 1e-12).any() for o in vals) for q in vals]
    t['pareto'] = False
    t.loc[pool.index, 'pareto'] = pareto
    front = t[t['pareto']]
    score = pd.Series(0.0, index=front.index)
    for k in keys:
        lo, hi = front[k].min(), front[k].max()
        score += weights[k] * ((front[k] - lo) / (hi - lo) if hi > lo else 0.0) ** 2
    t['score'] = float('nan')
    t.loc[front.index, 'score'] = score ** 0.5
    best = t.loc[t['score'].idxmin()].to_dict()
    return t, best


STAGE42_UNCERTAINTY = {
    'g': ('Сонячне випромінювання NASA', 0.10, '±10 % відн.'), 'ta': ('Температура зовнішнього повітря', 1.0, '±1 К'),
    'k': ('Коефіцієнт швидкості сушіння k', 0.10, '±10 % відн.'), 'x0': ('Початкова вологість', 0.5, '±0,5 % w.b.'),
    'eta0': ('η₀ колектора', 0.03, '±3 % відн.'), 'a1': ('a₁ колектора', 0.10, '±10 % відн.'), 'ua': ('UA теплообмінника', 0.15, '±15 % відн.'),
    'eps': ('Ефективність рекуператора', 0.05, '±0,05 абс.'), 'dp': ('Опір повітряного тракту', 0.20, '±20 % відн.'),
    'latent': ('Теплота плавлення PCM', 0.10, '±10 % відн.')}
STAGE42_ABSOLUTE = ('ta', 'x0', 'eps')


def stage42_outputs(s) -> dict:
    e = s['energy']
    return {'Тривалість сушіння, год': s['drying_hours'], 'SEC, кВт·год/кг': (e['hx'] + e['load']) / max(1e-9, s['water_evaporated_kg']),
            'Покриття теплоти, %': s['heat_coverage_pct'], 'Очікування нагріву, год': s['waiting_hours'],
            'Кінцева вологість, % w.b.': s['final_moisture_wb_pct']}


def stage42_scaled(b, z: dict) -> dict:
    """Застосовує відхилення (у стандартних похибках) до вихідних даних без повторного збирання."""
    f = {k: z.get(k, 0.0) * STAGE42_UNCERTAINTY[k][1] for k in STAGE42_UNCERTAINTY}
    m = lambda k: max(0.05, 1 + f[k])
    c = dict(b)
    c['g'], c['gpv'] = [q * m('g') for q in b['g']], [q * m('g') for q in b['gpv']]
    c['ta'] = [q + f['ta'] for q in b['ta']]
    c['k_scale'], c['ua_scale'], c['dp_scale'] = b['k_scale'] * m('k'), b['ua_scale'] * m('ua'), b['dp_scale'] * m('dp')
    c['col'] = dict(b['col'], eta0=b['col']['eta0'] * m('eta0'), a1_w_m2_k=b['col']['a1_w_m2_k'] * m('a1'))
    c['cfg'] = dict(b['cfg'], pcm_latent_kj_kg=b['cfg']['pcm_latent_kj_kg'] * m('latent'))
    w0 = b['x0'] / (1 + b['x0']) + f['x0'] / 100
    c['md'], c['x0'] = b['mass'] * (1 - w0), w0 / (1 - w0)
    c['eps_shift'] = f['eps']
    return c


def stage42_run_scaled(b, d, z, substep=600.0, night='Провітрювання') -> dict:
    """Те саме обладнання за інших вихідних даних."""
    c = stage42_scaled(b, z)
    dd = dict(d, eps=min(0.95, max(0.0, d['eps'] + c['eps_shift'])), cfg=dict(d['cfg'], pcm_latent_kj_kg=c['cfg']['pcm_latent_kj_kg']))
    dd['aero'] = dict(d['aero'], fan_w=d['aero']['fan_w'] * c['dp_scale'] / b['dp_scale'])
    return stage42_outputs(simulate_dryer_stage38(c, dd, night=night, max_substep_s=substep)[1])


def stage42_sensitivity(b, d, night='Провітрювання') -> pd.DataFrame:
    base = stage42_run_scaled(b, d, {}, night=night)
    rows = []
    for k, (name, _, txt) in STAGE42_UNCERTAINTY.items():
        lo, hi = stage42_run_scaled(b, d, {k: -1.0}, night=night), stage42_run_scaled(b, d, {k: 1.0}, night=night)
        rows.append(dict({'Параметр': name, 'Відхилення': txt}, **{f'Δ {o} (−)': lo[o] - base[o] for o in base}, **{f'Δ {o} (+)': hi[o] - base[o] for o in base}))
    return pd.DataFrame(rows)


def stage42_monte_carlo(b, d, n=100, seed=1, night='Провітрювання', progress=None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Latin hypercube, нормальні розподіли, обмежені ±2,5σ."""
    import numpy as np
    from statistics import NormalDist
    rng = np.random.default_rng(seed)
    keys = list(STAGE42_UNCERTAINTY)
    inv = NormalDist().inv_cdf
    u = np.column_stack([(rng.permutation(n) + rng.random(n)) / n for _ in keys])
    rows = []
    for i in range(n):
        z = {k: float(np.clip(inv(min(1 - 1e-9, max(1e-9, u[i, j]))), -2.5, 2.5)) for j, k in enumerate(keys)}
        rows.append(stage42_run_scaled(b, d, z, night=night))
        if progress:
            progress((i + 1) / n)
    t = pd.DataFrame(rows)
    q = t.quantile([0.05, 0.5, 0.95]).T
    q.columns = ['5 %', 'Медіана', '95 %']
    q.insert(0, 'Середнє', t.mean())
    q['Станд. відхилення'] = t.std()
    return t, q.reset_index(names='Показник')


# ---- Етапи 43–45 ------------------------------------------------------------------
def stage43_fit_collector(df: pd.DataFrame) -> dict:
    """η₀, a₁, a₂ методом найменших квадратів: q = η₀G − a₁ΔT − a₂ΔT² (ΔT від середньої T теплоносія)."""
    miss = [x for x in ('G', 'Tm', 'Ta', 'q') if x not in df]
    if miss:
        raise ValueError('У файлі немає стовпців: ' + ', '.join(miss) + '.')
    import numpy as np
    d = df[['G', 'Tm', 'Ta', 'q']].apply(pd.to_numeric, errors='coerce').dropna()
    if len(d) < 6:
        raise ValueError('Потрібно щонайменше 6 точок G, Tm, Ta, q.')
    dt = (d['Tm'] - d['Ta']).to_numpy()
    a = np.column_stack([d['G'], -dt, -dt * dt])
    c, _, rank, _ = np.linalg.lstsq(a, d['q'].to_numpy(), rcond=None)
    if rank < 3:
        raise ValueError('Дослід не розділяє η₀, a₁ та a₂: потрібні різні ΔT та G.')
    err = d['q'].to_numpy() - a @ c
    se = np.sqrt(np.diag(np.linalg.inv(a.T @ a)) * (err @ err) / max(1, len(d) - 3))
    return dict(eta0=c[0], a1=c[1], a2=c[2], se_eta0=se[0], se_a1=se[1], se_a2=se[2], rmse=float(np.sqrt(np.mean(err ** 2))), points=len(d))


def stage43_fit_midilli(df: pd.DataFrame) -> dict:
    """τ та n моделі Midilli (a = 1, b = −0,00205/τ) методом Гаусса — Ньютона."""
    import numpy as np
    start = stage43_fit_page(df)
    d = df[['t_min', 'MR']].apply(pd.to_numeric, errors='coerce').dropna()
    d = d[(d['t_min'] >= 0) & (d['MR'] <= 1.05)]
    time_, mr = d['t_min'].to_numpy(float), d['MR'].to_numpy(float)
    curve = lambda q: np.array([apple_mr(x / np.exp(q[0]), q[1], MATERIALS['apple']['beta']) for x in time_])
    q, lam = np.array([-np.log(start['k']) / start['n'], start['n']]), 1e-3
    err = mr - curve(q)
    for _ in range(100):
        jac = np.column_stack([(curve(q + s) - curve(q - s)) / 2e-5 for s in (np.array([1e-5, 0.0]), np.array([0.0, 1e-5]))])
        step = np.linalg.solve(jac.T @ jac + lam * np.eye(2), jac.T @ err)
        new = q + step
        new[1] = min(3.0, max(0.2, new[1]))
        e2 = mr - curve(new)
        if (e2 ** 2).sum() <= (err ** 2).sum():
            q, err, lam = new, e2, lam / 5
            if np.abs(step).max() < 1e-9:
                break
        else:
            lam *= 5
    tau = float(np.exp(q[0]))
    return dict(tau_min=tau, n=float(q[1]), k=tau ** -float(q[1]), rmse=float(np.sqrt(np.mean(err ** 2))), points=len(d))


def stage43_fit_page(df: pd.DataFrame) -> dict:
    """k та n моделі Page з лінеаризації ln(−ln MR) = ln k + n ln t."""
    miss = [x for x in ('t_min', 'MR') if x not in df]
    if miss:
        raise ValueError('У файлі немає стовпців: ' + ', '.join(miss) + '.')
    import numpy as np
    d = df[['t_min', 'MR']].apply(pd.to_numeric, errors='coerce').dropna()
    d = d[(d['t_min'] > 0) & (d['MR'] > 0) & (d['MR'] < 1)]
    if len(d) < 4:
        raise ValueError('Потрібно щонайменше 4 точки t_min > 0 та 0 < MR < 1.')
    n, lk = np.polyfit(np.log(d['t_min']), np.log(-np.log(d['MR'])), 1)
    fit = np.exp(-np.exp(lk) * d['t_min'] ** n)
    return dict(k=float(np.exp(lk)), n=float(n), rmse=float(np.sqrt(np.mean((d['MR'] - fit) ** 2))), points=len(d))


STAGE44_COLUMNS = {'moisture_wb_pct': 'Вологість продукту, % w.b.', 'air_in_c': 'T повітря перед продуктом, °C', 'air_out_c': 'T повітря після продукту, °C',
                   'air_out_rh_pct': 'RH після продукту, %', 'grain_temp_c': 'T продукту, °C', 'water_temp_c': 'T води в баку, °C',
                   'pcm_temp_c': 'T PCM, °C', 'pv_kw': 'Потужність ФЕМ, кВт', 'electric_load_kw': 'Електроспоживання, кВт', 'battery_soc_pct': 'SOC АКБ, %'}


def stage44_template(profile: pd.DataFrame) -> pd.DataFrame:
    t = profile.loc[profile['phase'] == 'Робочий цикл', []].copy()
    t.index.name = 'time_local'
    for c in STAGE44_COLUMNS:
        t[c] = ''
    return t.reset_index()


def stage45_compare(profile: pd.DataFrame, measured: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """MBE, RMSE, nRMSE, MAPE та R² у моменти вимірювань."""
    import numpy as np
    if 'time_local' not in measured:
        raise ValueError('У файлі немає стовпця time_local.')
    m = measured.copy()
    ts = pd.to_datetime(m['time_local'], errors='coerce')
    tz = profile.index.tz
    ts = ts.dt.tz_localize(tz) if ts.dt.tz is None else ts.dt.tz_convert(tz)
    m = m[ts.notna().to_numpy()]
    m.index = pd.DatetimeIndex(ts[ts.notna()])
    m = m.sort_index()
    rows, joined = [], pd.DataFrame(index=m.index)
    for c, name in STAGE44_COLUMNS.items():
        if c not in m:
            continue
        y = pd.to_numeric(m[c], errors='coerce')
        src = pd.to_numeric(profile[c], errors='coerce').dropna()
        inside = (m.index >= src.index.min()) & (m.index <= src.index.max()) if len(src) else [False] * len(m)
        y = y[inside].dropna()
        if len(y) < 3:
            continue
        idx = src.index.union(y.index)
        f = src.reindex(idx).interpolate('time').reindex(y.index)
        f = f[~f.index.duplicated()].reindex(y.index)
        e = f - y
        ss = float(((y - y.mean()) ** 2).sum())
        rng = float(y.max() - y.min())
        rows.append({'Величина': name, 'Точок': len(y), 'MBE': e.mean(), 'RMSE': float(np.sqrt((e ** 2).mean())),
                     'nRMSE, % розмаху': 100 * float(np.sqrt((e ** 2).mean())) / rng if rng > 0 else float('nan'),
                     'MAPE, %': 100 * float((e.abs() / y.abs().where(y.abs() > 1e-9)).mean()), 'R²': 1 - float((e ** 2).sum()) / ss if ss > 0 else float('nan')})
        joined[name + ' — дослід'], joined[name + ' — модель'] = y, f
    if not rows:
        raise ValueError('Не знайдено жодної величини з трьома й більше вимірюваннями в межах часу моделі.')
    return pd.DataFrame(rows), joined


def stage45_cross_check(profile, state) -> pd.DataFrame:
    """Незалежне порівняння середньої вологості зі зональною моделлю етапу 15 за однакової швидкості й T."""
    a = state['coupled_drying_profile']
    a = a[a['active_drying_command'].fillna(False).astype(bool)]
    a = a.set_index('time_local') if 'time_local' in a else a
    m = profile.loc[profile['fan_on'], ['moisture_wb_pct', 'air_out_c']]
    j = m.join(a[['zonal_average_moisture_end_wb_pct', 'zonal_air_outlet_temp_c']], how='inner')
    j['Різниця вологості, % w.b.'] = j['moisture_wb_pct'] - j['zonal_average_moisture_end_wb_pct']
    return j.rename(columns={'moisture_wb_pct': 'Вологість, етап 38', 'zonal_average_moisture_end_wb_pct': 'Вологість, етап 15',
                             'air_out_c': 'T на виході, етап 38', 'zonal_air_outlet_temp_c': 'T на виході, етап 15'})


def stage45_verification(b, d, night='Провітрювання') -> tuple[pd.DataFrame, pd.DataFrame]:
    """Верифікація без експерименту: збіжність за кроком і замикання балансів."""
    rows = []
    for sub in (600.0, 300.0, 120.0, 60.0):
        s = simulate_dryer_stage38(b, d, night=night, max_substep_s=sub)[1]
        rows.append({'Підкрок, с': s['substep_s'], 'Тривалість сушіння, год': s['drying_hours'], 'Теплота HX, кВт·год': s['energy']['hx'],
                     'Випарувано води, кг': s['water_evaporated_kg'], 'T води в кінці, °C': s['final_water_c'],
                     'Нев’язка бака, кВт·год': s['residual_tank_kwh'], 'Нев’язка камери, кВт·год': s['residual_chamber_kwh'],
                     'Нев’язка стінки, кВт·год': s['residual_wall_kwh'], 'Нев’язка електрики, кВт·год': s['residual_electric_kwh'],
                     'Нев’язка води, кг': s['residual_water_kg']})
    t = pd.DataFrame(rows)
    ref = t.iloc[-1]
    diff = pd.DataFrame([{'Підкрок, с': r['Підкрок, с'], **{f'{c}: відхилення від 60 с, %': 100 * (r[c] - ref[c]) / ref[c]
                         for c in ('Тривалість сушіння, год', 'Теплота HX, кВт·год', 'Випарувано води, кг')}} for _, r in t.iterrows()])
    return t, diff


# ---- Експорт (Додаток А) --------------------------------------------------------------
EXPORT_STAGES = (
    ('Етапи 1–5', 'mass_balance'), ('Етапи 6–8', 'weather_model'), ('Етап 9', 'psychro_model'), ('Етап 10', 'required_moisture_removal_profile'),
    ('Етап 11', 'dryer_geometry'), ('Етап 12', 'kinetic_model_definition'), ('Етап 13', 'equilibrium_moisture_profile'),
    ('Етап 14', 'heat_mass_transfer_input_profile'), ('Етап 15', 'coupled_drying_profile'), ('Етап 16', 'drying_performance_summary'),
    ('Етап 17', 'air_heating_profile'), ('Етап 18', 'evaporation_energy_profile'), ('Етап 19', 'product_heating_summary'),
    ('Етап 20', 'construction_thermal_capacity_summary'), ('Етап 21', 'heat_loss_profile'), ('Етап 22', 'recuperation_profile'),
    ('Етап 23', 'heat_balance_profile'), ('Етап 24', 'stage24_corrected_heat_balance_profile'), ('Етап 25', 'stage25_collector_profile'),
    ('Етап 26', 'stage26_load_profile'), ('Етап 27', 'stage27_design_cfg'), ('Етап 28', 'stage28_sizing_table'), ('Етап 29', 'stage29_verified_profile'),
    ('Етапи 30–38', 'stage38_profile'), ('Етап 36', 'stage36_night_table'), ('Час на завантаження', 'loads_time_table'), ('Порада за прогнозом', 'advice_table'), ('Партії за минулі роки', 'season_table'), ('Цикл завантажень', 'cycle_table'), ('Цикл завантажень: джерела енергії', 'cycle_sources'), ('Етап 39', 'stage39_equipment'), ('Етап 40', 'stage40_table'), ('Етап 40: джерела енергії', 'stage40_sources'),
    ('Етап 41', 'stage41_table'), ('Етап 42: оптимізація', 'stage42_table'), ('Етап 42: невизначеність', 'stage42_mc_summary'),
    ('Етап 43', 'stage43_fits'), ('Етапи 44–45', 'stage45_metrics'), ('Етап 45: верифікація', 'stage45_verification'), ('Етап 46', 'stage46_summary_table'))


def build_export_zip(state: dict) -> bytes:
    """ZIP зі знімком стану: CSV, Excel, JSON, наявність етапів, діагностика NaN/Inf. Нічого не перераховує."""
    import importlib.util
    import json
    import zipfile
    from datetime import timezone
    import numpy as np

    def plain(v):
        if isinstance(v, dict):
            return {str(k): plain(q) for k, q in v.items()}
        if isinstance(v, (list, tuple)):
            return [plain(q) for q in v]
        if isinstance(v, (np.integer, np.floating, np.bool_)):
            v = v.item()
        if isinstance(v, float) and not np.isfinite(v):
            return None
        return v if isinstance(v, (int, float, str, bool, type(None))) else str(v)

    def naive(df):
        out = df.reset_index() if df.index.name or not isinstance(df.index, pd.RangeIndex) else df.copy()
        for c in out.columns:
            if isinstance(out[c].dtype, pd.DatetimeTZDtype):
                out[c] = out[c].dt.tz_localize(None)
        out.columns = [str(c) for c in out.columns]
        return out

    frames = {k: v for k, v in state.items() if isinstance(v, pd.DataFrame)}
    dicts = {k: v for k, v in state.items() if isinstance(v, dict)}
    avail = pd.DataFrame([{'Етап': a, 'Ключ': k, 'Наявний': 'так' if k in state else 'ні'} for a, k in EXPORT_STAGES])
    diag = []
    for k, f in frames.items():
        for c in f.columns:
            s = pd.to_numeric(f[c], errors='coerce') if f[c].dtype.kind in 'fiu' else None
            if s is None:
                continue
            a = s.to_numpy(dtype=float)
            bad = ~np.isfinite(a)
            if bad.any():
                diag.append({'Таблиця': k, 'Стовпець': str(c), 'NaN': int(np.isnan(a).sum()), '+Inf': int(np.isposinf(a).sum()),
                             '−Inf': int(np.isneginf(a).sum()), 'Перші рядки': ', '.join(map(str, f.index[bad][:3]))})
    inv = pd.DataFrame([{'Ключ': str(k), 'Тип': type(v).__name__, 'Експорт': 'CSV і Excel' if k in frames else 'JSON' if k in dicts else 'перелік'}
                        for k, v in state.items()])
    stamp = datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M UTC')
    n_ok = int((avail['Наявний'] == 'так').sum())
    readme = (f'# Результати моделі сонячної сушарки\n\nСформовано: {stamp}\n\nНаявні результати: {n_ok} з {len(avail)} (див. availability.csv).\n\n'
              'Архів є знімком поточної сесії: розрахунки не повторювалися, пропуски не замінено нулями.\n'
              'NaN у diagnostics.csv не завжди помилка: частина величин визначена лише вдень або лише вночі.\n'
              'Перед поширенням переглянь склад архіву: він містить координати й вихідні дані.\n')
    buf, xl = BytesIO(), BytesIO()
    used = set()
    has_excel = importlib.util.find_spec('openpyxl') is not None
    if has_excel:
        with pd.ExcelWriter(xl, engine='openpyxl') as wr:
            avail.to_excel(wr, sheet_name='Наявність', index=False)
            for k, f in frames.items():
                if len(f) > 1_000_000 or f.shape[1] > 16_000:
                    continue
                name = re.sub(r'[\[\]:*?/\\]', '_', k)[:28]
                while name in used:
                    name = name[:25] + f'_{len(used) % 100}'
                used.add(name)
                naive(f).to_excel(wr, sheet_name=name, index=False)
    with zipfile.ZipFile(buf, 'w', zipfile.ZIP_DEFLATED) as z:
        z.writestr('README.md', readme)
        if has_excel:
            z.writestr('excel/Solar_Dryer_Results.xlsx', xl.getvalue())
        for k, f in frames.items():
            z.writestr(f"csv/{re.sub(r'[^0-9A-Za-z_]', '_', k)}.csv", naive(f).to_csv(index=False).encode('utf-8-sig'))
        z.writestr('inputs_and_summaries.json', json.dumps(plain(dicts), ensure_ascii=False, indent=1))
        for name, f in (('availability.csv', avail), ('diagnostics.csv', pd.DataFrame(diag)), ('session_inventory.csv', inv)):
            z.writestr(name, f.to_csv(index=False).encode('utf-8-sig'))
        z.writestr('report_summary.json', json.dumps({'created_utc': stamp, 'tables': len(frames), 'dicts': len(dicts), 'stages_available': n_ok,
                                                      'stages_total': len(avail), 'columns_with_nan_or_inf': len(diag)}, ensure_ascii=False, indent=1))
    return buf.getvalue()


# ---- Формули етапів 30–46 ---------------------------------------------------------------
# Розмітка: _{…} нижній, ^{…} верхній індекс; $…$ — змінна в тексті позначень.
STAGE_TITLES = {
    30: 'Теплообмінник «тепловий акумулятор → сушильний агент»', 31: 'Аеродинамічний і гідравлічний розрахунки',
    32: 'Вироблення електроенергії фотоелектричними модулями', 33: 'Електричні навантаження та їхні графіки',
    34: 'Акумуляторна батарея та змінний SOC', 35: 'Алгоритм керування енергетичними потоками',
    36: 'Нічна термогігрометрична модель камери', 37: 'Спряжений ітераційний розрахунок', 38: 'Єдина часова модель і баланси енергії',
    39: 'Підбір обладнання й технічна здійсненність', 40: 'Енергетичні показники та продуктивність', 41: 'Ексергетичний аналіз',
    42: 'Оптимізація, чутливість і невизначеність', 43: 'Експериментальні дослідження компонентів', 44: 'Інтегральний експеримент установки',
    45: 'Верифікація й валідація моделі', 46: 'Фінальний розрахунок і підсумок'}

STAGE_FORMULAS = {
    30: [
        ('30.1', 'потрібна теплова потужність HX', 'Q̇_{HX}=ṁ_{a}c_{p,a}(T_{суш}−T_{рек})+Q̇_{кам→стінка}',
         '$ṁ_{a}$ — витрата сухого повітря, кг/с; $c_{p,a}$ — теплоємність вологого повітря, кДж/(кг·К); $T_{суш}$ — температура сушіння, °C; $T_{рек}$ — температура свіжого повітря після рекуператора, °C.'),
        ('30.2', 'витрата води через HX', 'ṁ_{в}=K_{HX}Q̇_{HX}/(c_{p,в}ΔT_{в})',
         '$K_{HX}$ — запас потужності; $ΔT_{в}$ — охолодження води в HX, К.'),
        ('30.3', 'кількість одиниць переносу та відношення водяних еквівалентів', 'NTU=UA/C_{min},    C_{r}=C_{min}/C_{max},    C=ṁc_{p}',
         '$UA$ — теплопередавальна здатність HX, кВт/К; $C_{min}$, $C_{max}$ — менший і більший водяні еквіваленти повітря та води, кВт/К.'),
        ('30.4', 'ефективність перехресної течії', 'ε=1−exp{(NTU^{0,22}/C_{r})[exp(−C_{r}NTU^{0,78})−1]}',
         '$ε$ — ефективність HX; обидва потоки не перемішуються.'),
        ('30.5', 'найбільша потужність за поточної температури бака', 'Q̇_{HX,max}=εC_{min}(T_{в}−T_{рек})',
         '$T_{в}$ — температура води в баку, °C. Обчислюється на кожному кроці часу.'),
        ('30.6', 'перевірка через середній логарифмічний напір і площа', 'ΔT_{лог}=(ΔT_{1}−ΔT_{2})/ln(ΔT_{1}/ΔT_{2}),    A_{HX}=UA/U',
         '$ΔT_{1}$, $ΔT_{2}$ — різниці температур на кінцях HX, К; $U$ — коефіцієнт теплопередачі, Вт/(м²·К).')],
    31: [
        ('31.1', 'опір зернового шару (для пшениці)', 'Δp_{ш}/δ_{ш}=a·v^{2}/ln(1+b·v),    a=2,70·10^{4},    b=8,77',
         '$Δp_{ш}$ — втрата тиску в шарі, Па; $δ_{ш}$ — дійсна товщина шару пшениці, м; $v$ — швидкість повітря, м/с. Область даних: 0,0056–0,203 м/с.'),
        ('31.1я', 'опір лотка зі скибками (для яблук)', 'Δp_{ш}=ζ_{л}ρv^{2}/2,    ζ_{л}=[0,707(1−f)^{0,5}+1−f]^{2}/f^{2},    f=1−m_{0}/(ρ_{ск}δ_{ск}A_{суш})',
         '$f$ — частка лотка, не закрита скибками; $ρ_{ск}$ — густина свіжих яблук, кг/м³ (припущення 840); $δ_{ск}$ — товщина скибки, м. Залежність для перфорованої перешкоди — Ідельчик.'),
        ('31.2', 'товщина шару за насипною густиною', 'δ_{ш}=m_{0}/(ρ_{нас}A_{суш})', '$m_{0}$ — маса партії, кг; $A_{суш}$ — площа лотків, м².'),
        ('31.3', 'коефіцієнт тертя', 'λ=0,25/[lg(Δ/(3,7d)+5,74/Re^{0,9})]^{2}', '$Δ$ — шорсткість, м; $d$ — діаметр, м. Для $Re$ < 2300: $λ$ = 64/$Re$.'),
        ('31.4', 'втрата тиску в каналі або трубі', 'Δp=(λL/d+Σζ)ρv^{2}/2', '$L$ — довжина, м; $Σζ$ — сума місцевих опорів.'),
        ('31.5', 'повний опір повітряного тракту', 'Δp_{Σ}=Δp_{ш}+Δp_{сіт}+Δp_{HX}+2Δp_{рек}+Δp_{пов}',
         'Один вентилятор на виході з камери долає опір усього тракту; рекуператор ураховано двічі — за двома каналами.'),
        ('31.6', 'електрична потужність вентилятора й насоса', 'P=K_{p}V̇Δp/η', '$K_{p}$ — запас за тиском (для вентилятора); $V̇$ — витрата, м³/с; $η$ — повний ККД.')],
    32: [
        ('32.1', 'температура фотоелемента', 'T_{фе}=T_{a}+(NOCT−20)G_{POA}/800', '$G_{POA}$ — опромінення площини ФЕМ, Вт/м² (формули 25.1–25.4); $NOCT$ — номінальна робоча температура, °C.'),
        ('32.2', 'потужність ФЕМ', 'P_{ФЕМ}=P_{пік}(G_{POA}/1000)[1+γ(T_{фе}−25)]η_{DC}', '$P_{пік}$ — пікова потужність, кВт; $γ$ — температурний коефіцієнт, 1/К; $η_{DC}$ — ККД тракту постійного струму.')],
    33: [
        ('33.1', 'електричне навантаження', 'P_{нав}=P_{контр}+P_{вент}+P_{нас,кол}+P_{нас,HX}+P_{ТЕН}', 'Кожен доданок діє лише тоді, коли відповідний пристрій увімкнув алгоритм етапу 35.'),
        ('33.2', 'спожита електроенергія', 'E_{ел}=ΣP_{нав,k}Δt', '$Δt$ — крок часу, год.')],
    34: [
        ('34.1', 'заряд і розряд АКБ', 'E_{АКБ,k+1}=E_{АКБ,k}+η_{з}P_{з}Δt−P_{р}Δt/η_{р}', '$P_{з}$, $P_{р}$ — потужності заряду й розряду, кВт; $η_{з}$, $η_{р}$ — відповідні ККД.'),
        ('34.2', 'стан заряду та обмеження', 'SOC=E_{АКБ}/E_{ном},    1−DOD≤SOC≤1,    P_{з},P_{р}≤C_{rate}E_{ном}', '$DOD$ — допустима глибина розряду; $C_{rate}$ — допустимий струм у частках ємності.'),
        ('34.3', 'потрібна енергоємність', 'E_{ном}≥P_{кр}τ_{авт}/(DOD·η_{р})', '$P_{кр}$ — потужність вентилятора, насосів і контролера, кВт; $τ_{авт}$ — час автономної роботи, год. ФЕМ — найменша кількість модулів без дефіциту за розрахункової погоди.')],
    35: [
        ('35.1', 'увімкнення заряду', 'q̇_{u}(T_{в})≥q̇_{вкл}  і  T_{в}<T_{max}', '$q̇_{u}$ — питома корисна потужність колектора за поточної температури бака, Вт/м². Після заповнення бака насос вмикається знову, коли $T_{в}$ знизиться на заданий гістерезис.'),
        ('35.2', 'увімкнення сушіння й розряду', 'X̄>X_{кін}  і  T_{вх}≥T_{вх,min}', '$X̄$ — середній вологовміст партії; $T_{вх}$ — досяжна температура повітря перед продуктом, °C.'),
        ('35.3', 'увімкнення ТЕН', 'T_{в}<T_{суш}+ΔT_{HX,розр}  і  (P_{ФЕМ}>P_{нав}  або  SOC>SOC_{ТЕН})', 'ТЕН працює лише до завершення сушіння партії та не раніше заданого випередження.'),
        ('35.4', 'режим заряду: узгодження потоків за заявкою', 'Q_{2}k_{2}+Q_{6}k_{6}≥Q_{4}k_{4}+Q_{9}k_{9}+Q_{погл}k_{погл}+Q_{втр}k_{втр}', '$Q_{2}$ — теплота колектора; $Q_{6}$ — теплота повітря з довкілля; $Q_{4}$ — накопичена баком; $Q_{9}$ — повернена в довкілля; $Q_{погл}$ — поглинута продуктом; $Q_{втр}$ — втрати.'),
        ('35.5', 'режим розряду: узгодження потоків за заявкою', 'Q_{4}k_{4}+Q_{5}k_{5}+Q_{6}k_{6}≥Q_{9}k_{9}+Q_{погл}k_{погл}+Q_{втр}k_{втр}', '$Q_{4}$ — теплота, віддана баком; $Q_{5}$ — теплота ТЕН. У моделі всі $k_{i}$ = 1, теплоту вентилятора й колектора під час розряду враховано окремо.'),
        ('35.6', 'денний режим за сонцем', 't−t_{с}≤τ_{дод},    G(t_{с})≥G_{вкл}', '$t$ — поточний час; $t_{с}$ — останній момент, коли сонця було досить; $G$ — сумарна опроміненість горизонтальної поверхні, Вт/м²; $G_{вкл}$ — поріг; $τ_{дод}$ — час сушіння після сонця, год (вкладка 2). Решта часу — нічний режим. Без цього правила межі задає годинник.')],
    36: [
        ('36.1', 'активність води продукту (обернена формула 13.1)', 'a_{w}=r/(1+r),    r=[X/(C_{1}+C_{2}T_{p})]^{C_{3}}', '$a_{w}$ — рівноважна відносна вологість повітря над продуктом, частка. Коефіцієнти $C_{1}$–$C_{3}$ — з етапу 13 для вибраного продукту.'),
        ('36.2', 'вологовміст повітря камери', 'd_{кам}=(β_{з}A_{з}d_{з}+ṁ_{вент}d_{a}+Σβ_{ст}A_{ст}d_{нас,ст})/(β_{з}A_{з}+ṁ_{вент}+Σβ_{ст}A_{ст})', '$β=h/c_{p}$ — коефіцієнт масовіддачі за аналогією Льюїса, кг/(м²·с); стінка входить до сум лише тоді, коли на ній конденсується волога.'),
        ('36.3', 'температура повітря камери', 'T_{кам}=(Q̇_{HX}+h_{з}A_{з}T_{p}+Σh_{ст}A_{ст}T_{ст}+ṁ_{вент}c_{p}T_{a})/(h_{з}A_{з}+Σh_{ст}A_{ст}+ṁ_{вент}c_{p})', '$T_{ст}$ — температура внутрішньої поверхні огородження, °C.'),
        ('36.4', 'запас до конденсації', 'ΔT_{конд}=T_{ст}−T_{dp}(d_{кам})', 'Нічний режим вмикається, якщо $ΔT_{конд}$ менше за заданий запас; «Підігрів і провітрювання» — з випередженням.'),
        ('36.5', 'маса конденсату', 'Δm_{конд}=β_{ст}A_{ст}max(d_{кам}−d_{нас,ст};0)Δt', '$d_{нас,ст}$ — вологовміст насиченого повітря за температури стінки, кг/кг.'),
        ('36.6', 'зміна вологості продукту вночі', 'm_{ср}ΔX=−ṁ_{вент}(d_{кам}−d_{a})Δt−Δm_{конд}', 'Додатний $ΔX$ означає регідратацію продукту.')],
    37: [
        ('37.1', 'тепловий баланс зони продукту', '(C_{p}/Δt)(T_{p}′−T_{p})=ε_{з}ṁ_{a}c_{p,a}(T_{a}−T_{p}′)−ṁ_{вип}h_{fg}(T_{p}′)', '$C_{p}$ — теплоємність продукту в зоні, кДж/К; $T_{p}′$ — температура продукту наприкінці кроку, °C.'),
        ('37.2', 'ефективність теплообміну повітря з продуктом у зоні', 'ε_{з}=1−exp[−h_{p}A_{p}/(ṁ_{a}c_{p,a})]', '$h_{p}$ — за Wakao [8], як на етапі 24; $A_{p}$ — поверхня продукту в зоні, м². Для скибок яблук $h_{p}$ — як для плоскої поверхні, $A_{p}=A_{ск}$.'),
        ('37.2я', 'межа зовнішнього масообміну (для яблук)', 'ṁ_{вип}≤(h_{ск}/c_{p,a})A_{ск}(d_{пов}−d_{a}),    A_{ск}=2m_{0}/(ρ_{ск}δ_{ск})', '$h_{ск}$ — тепловіддача плоскої скибки, Вт/(м²·К); $d_{пов}$ — вологовміст повітря біля поверхні за її температури й активності води; $A_{ск}$ — дві поверхні скибок, м².'),
        ('37.3', 'умова насичення', 'd_{вих}≤d_{нас}(T_{вих})', 'Якщо повітря насичується, випаровування в зоні зменшується.'),
        ('37.4', 'критерій збіжності', '|T_{вих}^{(j+1)}−T_{вих}^{(j)}|<0,01 К', 'Ітерація зв’язує вихід камери, рекуператор, HX, стінку та продукт.')],
    38: [
        ('38.1', 'баланс бака', 'ΔU_{бак}=E_{кол}+E_{ТЕН}−E_{HX}−E_{втр,бак}', '$U_{бак}$ — внутрішня енергія води й PCM.'),
        ('38.2', 'баланс камери', 'ΔH_{прод}=E_{HX}+E_{вент}+H_{пов,вх}−H_{пов,вих}−E_{кам→стінка}', '$H_{пов}$ — ентальпія потоку повітря з водяною парою.'),
        ('38.3', 'баланс шини постійного струму', 'E_{ФЕМ}+E_{дефіцит}=E_{нав}+E_{надл}+E_{втр,АКБ}+ΔE_{АКБ}', '$E_{надл}$ — невикористана енергія ФЕМ.'),
        ('38.4', 'цикл завантажень: зміна партії', 'X_{ср}≤X_{к}  →  N=N+1,  X=X_{0},  T_{p}=T_{a}', '$N$ — кількість висушених партій. Нова партія починає сохнути після перезавантаження тривалістю $τ_{зав}$.'),
        ('38.5', 'цикл завантажень: баланс камери зі зміною партій', 'ΔH_{прод}=E_{HX}+E_{вент}+H_{пов,вх}−H_{пов,вих}−E_{кам→стінка}+Σ(H_{нова}−H_{суха})', '$H_{нова}$, $H_{суха}$ — ентальпія завантаженого вологого та вивантаженого сухого продукту.'),
        ('38.6', 'час на задану кількість завантажень', 'τ_{N}=t_{кін,N}−t_{поч}', '$t_{поч}$ — початок процесу; $t_{кін,N}$ — момент, коли $X_{ср}≤X_{к}$ для останнього завантаження $N$. До $τ_{N}$ входять сушіння, ночі, очікування теплоти й перезавантаження. Ряд погоди програма подовжує сама.'),
        ('38.7', 'умова завантаження партії', 'τ_{j}=t_{кін,j}−t_{зав,j}≤τ_{max}', '$t_{зав,j}$ — момент завантаження партії $j$; $t_{кін,j}$ — момент, коли вона висохне за прогнозом погоди; $τ_{max}$ — найдовше допустиме перебування вологої партії в камері (припущення). Якщо умову не виконано, партію не завантажують і повторюють перевірку наступного ранку.')],
    39: [
        ('39.1', 'умова достатності бака', 'τ_{очік}=0  і  1−E_{HX}/E_{потр}≤δ', '$τ_{очік}$ — час, коли сушіння чекає на теплоту; $δ$ — допустима частка непокритої потреби. Береться найменша енергоємність, що виконує умову за розрахункової погоди.'),
        ('39.2', 'потужність ТЕН', 'P_{ТЕН}≥k_{ТЕН}E_{потр}/τ_{вип}', '$k_{ТЕН}$ — частка потреби партії; $τ_{вип}$ — випередження, год. Це верхня межа; остаточну потужність обмежує формула 39.3.'),
        ('39.3', 'межа живлення ТЕН', 'P_{ТЕН}≤P_{ФЕМ}', '$P_{ФЕМ}$ — номінальна потужність ФЕМ, кВт. Мережі немає, а АКБ береже енергію для вентилятора, автоматики й нічного режиму.'),
        ('39.4', 'умова автономності', 'E_{деф}≤0{,}001E_{ел},    m_{конд}=0,    ΔT_{конд}≥ΔT_{зад}−0{,}1', 'Для режиму «Підігрів і провітрювання» перевіряється за похмурої та фактичної погоди; беруться найменші АКБ і ФЕМ, що її виконують для всіх завантажень. $E_{деф}$ — нестача електроенергії, кВт·год.')],
    40: [
        ('40.1', 'питомі витрати енергії', 'SEC=(E_{HX}+E_{ел})/Δm_{в}', 'кВт·год на 1 кг видаленої води; $E_{ел}$ — електроенергія вентилятора, насосів і контролера за весь ряд.'),
        ('40.2', 'питоме вологовидалення', 'SMER=Δm_{в}/(E_{HX}+E_{ел})', 'кг води на 1 кВт·год.'),
        ('40.3', 'ККД сушіння', 'η_{суш}=Δm_{в}h_{fg}/(E_{HX}+E_{ел})', '$h_{fg}$ — теплота пароутворення, кВт·год/кг.'),
        ('40.4', 'частка сонячної теплоти', 'f_{с}=E_{кол}/(E_{кол}+E_{ТЕН})', 'ТЕН також живиться від ФЕМ, тому зовнішньої енергії установка не споживає.'),
        ('40.5', 'частка джерела у використаній енергії', 'f_{j}=100·E_{j}/ΣE_{j}', '$E_{j}$ — енергія, отримана від джерела $j$: колектора напряму, води бака, PCM, ТЕН, рекуператора, ФЕМ напряму, АКБ, кВт·год.'),
        ('40.6', 'поділ теплоти HX за походженням', 'Q̇_{напр}=min(Q̇_{HX};Q̇_{кол}+Q̇_{ТЕН}),    Q̇_{зап}=Q̇_{HX}−Q̇_{напр}', '$Q̇_{напр}$ — теплота, яка надходить у бак і одразу йде в HX; $Q̇_{зап}$ — теплота із запасу бака. Запас ділиться між водою та PCM пропорційно теплоті, яку кожен із них віддає; теплота, раніше накопичена від ТЕН, належить ТЕН. Правило поділу — припущення.')],
    41: [
        ('41.1', 'питома ексергія вологого повітря', 'e_{x}=(c_{p,a}+c_{p,v}d)[T−T_{0}−T_{0}ln(T/T_{0})]+R_{a}T_{0}{(1+1,608d)ln[(1+1,608d_{0})/(1+1,608d)]+1,608d·ln(d/d_{0})}', '$T_{0}$, $d_{0}$ — поточні параметри зовнішнього повітря; температури в К.'),
        ('41.2', 'ексергія сонячного випромінювання (Petela)', 'Ex_{с}=AG_{POA}[1−4T_{0}/(3T_{с})+(T_{0}/T_{с})^{4}/3]', '$T_{с}$ = 5777 К.'),
        ('41.3', 'ексергія теплового потоку', 'Ex_{Q}=Q(1−T_{0}/T)', '$T$ — температура, за якої передається теплота, К.'),
        ('41.4', 'деструкція ексергії елемента', 'Ex_{д}=ΣEx_{вх}−ΣEx_{вих},    η_{ex}=ΣEx_{вих}/ΣEx_{вх}', 'Для розсіювальних елементів $η_{ex}$ не визначається.')],
    42: [
        ('42.1', 'цільова функція', 'F=[Σw_{i}((f_{i}−f_{i,min})/(f_{i,max}−f_{i,min}))^{2}]^{1/2}→min', '$f_{i}$ — SEC, тривалість сушіння, площа колектора, об’єм бака; $w_{i}$ — вагові коефіцієнти. Мінімум шукається серед варіантів Парето.'),
        ('42.2', 'обмеження', '0,15≤v≤1,00 м/с,    ΔW_{шарів}≤ΔW_{доп},    T_{p}≤T_{p,max}', '$ΔW_{шарів}$ — різниця вологості останнього й першого шарів, % w.b.'),
        ('42.3', 'чутливість', 'Δy_{i}=y(x_{i}±u_{i})−y(x_{i})', '$u_{i}$ — прийнята невизначеність вихідної величини; обладнання незмінне.')],
    43: [
        ('43.1', 'параметри колектора з досліду', 'q̇_{u}=η_{0}G−a_{1}(T_{m}−T_{a})−a_{2}(T_{m}−T_{a})^{2}', 'Найменші квадрати за виміряними $G$, $T_{m}$, $T_{a}$, $q̇_{u}$.'),
        ('43.2', 'параметри моделі Page з досліду', 'ln(−ln MR)=ln k+n·ln t', '$MR$ — безрозмірна вологість; $t$ — час, хв. Для пшениці.'),
        ('43.2я', 'параметри моделі Midilli з досліду (для яблук)', 'MR=exp[−(t/τ)^{n}]−0,00205·t/τ', 'Найменші квадрати за $τ$ і $n$; $k=τ^{−n}$.')],
    44: [],
    45: [
        ('45.1', 'середнє зміщення та середньоквадратична похибка', 'MBE=Σ(y_{м}−y_{д})/N,    RMSE=[Σ(y_{м}−y_{д})^{2}/N]^{1/2}', '$y_{м}$, $y_{д}$ — значення моделі та досліду в той самий момент часу.'),
        ('45.2', 'коефіцієнт детермінації', 'R^{2}=1−Σ(y_{м}−y_{д})^{2}/Σ(y_{д}−ȳ_{д})^{2}', '$ȳ_{д}$ — середнє дослідне значення.')],
    46: [],
}


def stage_markup_to_latex(text: str) -> str:
    """Розмітка формул → LaTeX: крапка/риска над символом, індекси, кирилиця в \\text."""
    import re as _re
    s = text
    s = _re.sub('(.)\u0307', r'\\dot{\1}', s)
    s = _re.sub('(.)\u0304', r'\\bar{\1}', s)
    for a, b_ in (('Q̇', r'\dot{Q}'), ('ṁ', r'\dot{m}'), ('V̇', r'\dot{V}'), ('ȳ', r'\bar{y}')):
        s = s.replace(a, b_)
    s = s.replace('{(NTU', r'\{(NTU').replace('−1]}', r'−1]\}').replace('{(1+1,608d)', r'\{(1+1,608d)').replace('ln(d/d_{0})}', r'ln(d/d_{0})\}')
    s = _re.sub('[А-Яа-яІіЇїЄєҐґ]+(?:/[а-яіїє]+)?', lambda m: r'\text{' + m.group(0) + '}', s)
    s = s.replace('′', "'").replace(',', '{,}').replace('  ', r'\;\;').replace('→', r'\to ').replace('°', r'^{\circ}')
    for f in ('exp', 'max', 'ln', 'lg'):
        s = _re.sub(r'(?<![A-Za-z\\{,])' + f + r'(?![A-Za-z}])', r'\\' + f + ' ', s)
    return s.replace('−', '-').replace('·', r'\cdot ').replace('≤', r'\le ').replace('≥', r'\ge ').replace('Σ', r'\sum ').replace('%', r'\%')


def stage_text_to_markdown(text: str) -> str:
    import re as _re
    return _re.sub(r'\$([^$]+)\$', lambda m: '$' + stage_markup_to_latex(m.group(1)) + '$', text)


# ---- Етапи 43 і 46: програма дослідів та підсумок -----------------------------------------
STAGE43_PROGRAM = [
    ('Сонячний колектор', 'G, T теплоносія на вході й виході, T повітря, витрата', 'η₀, a₁, a₂ (етап 25)'),
    ('Тепловий акумулятор', 'T води на кількох висотах, T PCM, T повітря, теплота заряду й розряду', 'UA бака, UA вода–PCM, теплота плавлення (етапи 27–29)'),
    ('Теплообмінник', 'T і витрати води та повітря на вході й виході, перепади тиску', 'UA та опір HX (етапи 30–31)'),
    ('Рекуператор', 'T та RH обох потоків на вході й виході, перепади тиску', 'Ефективність рекуперації, опір (етапи 22, 31)'),
    ('Шар продукту і тракт', 'v, перепад тиску на лотку й на всьому тракті', 'Опір шару та мережі, потужність вентилятора (етап 31)'),
    ('Кінетика сушіння', 'Маса зразка в часі за сталих T, RH, v, починаючи з початкової вологості продукту', 'k, n кінетичної моделі (етап 12)'),
    ('ФЕМ та АКБ', 'G, T модуля, струм і напруга ФЕМ, АКБ і навантажень', 'γ, NOCT, ККД АКБ (етапи 32–34)'),
    ('Огородження камери', 'T внутрішньої та зовнішньої поверхонь, T і RH повітря вночі', 'h, точка роси, конденсація (етапи 21, 36)'),
]


def stage46_summary(b, d, s, ex) -> pd.DataFrame:
    """Підсумкова таблиця енергетичного та ексергетичного аналізів."""
    e, m = s['energy'], max(1e-9, s['water_evaporated_kg'])
    el = e['fan'] + e['pump_c'] + e['pump_h'] + e['ctrl']
    rows = [
        ('Режим', 'Швидкість повітря, м/с', d['v'], 2), ('Режим', 'Витрата повітря, м³/год', d['aero']['flow_m3_h'], 0), ('Режим', 'Температура сушіння, °C', d['tdry'], 0),
        ('Режим', 'Тривалість сушіння, год', s['drying_hours'], 2), ('Режим', 'Кінцева вологість, % w.b.', s['final_moisture_wb_pct'], 2),
        ('Режим', 'Різниця вологості шарів, % w.b.', s['moisture_spread_pct'], 2), ('Режим', 'Найвища температура продукту, °C', s['max_grain_temp_c'], 1),
        ('Обладнання', 'Площа колектора, м²', d['area'], 0), ('Обладнання', 'Внутрішній об’єм бака, л', d['tank']['tank_internal_volume_m3'] * 1000, 0),
        ('Обладнання', 'Вода в баку, л', d['vw'] * 1000, 0), ('Обладнання', 'PCM, кг', d['mpcm'], 0), ('Обладнання', 'UA теплообмінника, Вт/К', d['hx']['ua_w_k'], 0),
        ('Обладнання', 'Вентилятор, Вт', d['aero']['fan_w'], 0), ('Обладнання', 'ФЕМ, Вт', d['pv_kwp'] * 1000, 0), ('Обладнання', 'АКБ, кВт·год', d['bat_kwh'], 2), ('Обладнання', 'ТЕН, Вт', d['ten_kw'] * 1000, 0),
        ('Енергія', 'Теплота, передана сушильному агенту, кВт·год', e['hx'], 2), ('Енергія', 'Теплота рекуперації, кВт·год', e['rec'], 2), ('Енергія', 'Електроенергія, кВт·год', el, 2),
        ('Енергія', 'Питомі витрати енергії SEC, кВт·год/кг води', (e['hx'] + el) / m, 2),
        ('Енергія', 'ККД сушіння, %', 100 * m * (2501 - 2.326 * min(45.0, d['tdry'])) / 3600 / (e['hx'] + el), 1),
        ('Енергія', 'Частка енергії із зовнішньої мережі, %', 0.0 if s['electric_unmet_kwh'] <= 1e-9 else float('nan'), 0),
        ('Ексергія', 'Ексергія сонячного випромінювання, кВт·год', ex['solar_exergy_kwh'], 1), ('Ексергія', 'Деструкція і втрати, кВт·год', ex['destroyed_kwh'], 1),
        ('Ексергія', 'Ексергетичний ККД сушіння, %', ex['drying_pct'], 1), ('Ексергія', 'Загальний ексергетичний ККД, %', ex['overall_pct'], 3)]
    return pd.DataFrame([(g, n, f'{v:.{k}f}' if v == v else '—') for g, n, v, k in rows], columns=['Група', 'Показник', 'Значення'])


st.set_page_config(
    page_title="Модель сонячної сушарки",
    page_icon="☀️",
    layout="wide",
)

st.title("Модель комплексної сонячної сушарки")
st.caption(
    "Етапи 1–46: вихідні дані, масовий баланс, режими, "
    "погодні дані, психрометрія, геометрія, кінетика сушіння, "
    "рівноважна вологість, тепло- і масообмін сушильної камери, "
    "сонячний колектор, нічна теплова потреба, підбір і перевірка акумулятора вода + PCM, "
    "теплообмінник, електрична частина, автоматичне керування, показники, ексергія, оптимізація та валідація."
)

try:
    sheet_url = get_products_sheet_url()
    products = apply_product_reference(load_products(sheet_url))
except Exception as exc:
    st.error(str(exc))
    st.stop()

tab_product, tab_process, tab_weather, tab_psychro, tab_removal, tab_geometry, tab_kinetics, tab_equilibrium, tab_heat_mass, tab_coupled, tab_performance, tab_air_heating, tab_evaporation, tab_product_heating, tab_construction_heating, tab_heat_losses, tab_recuperation, tab_heat_balance, tab_dynamic_closure, tab_solar_collector, tab_storage_load, tab_storage_material, tab_storage_sizing, tab_storage_verification, tab_heat_exchanger, tab_electric, tab_coupled_system, tab_equipment, tab_indicators, tab_optimization, tab_validation, tab_final, tab_export, tab_cycle = st.tabs(
    [
        "1. Продукт",
        "2. Тривалість і режими",
        "3. Погодні дані NASA POWER",
        "4. Стан вологого повітря",
        "5. Потрібна швидкість сушіння",
        "6. Геометрія камери і шару",
        "7. Кінетична модель сушіння",
        "8. Рівноважна вологість",
        "9. Тепло- і масообмін",
        "10. Спільний розрахунок сушіння",
        "11. Перевірка продуктивності",
        "12. Нагрівання сушильного агента",
        "13. Випаровування вологи",
        "14. Нагрівання продукту",
        "15. Конструкція і теплоємність",
        "16. Теплові втрати",
        "17. Рекуперація",
        "18. Зведений тепловий баланс",
        "19. Динаміка продукту і конструкції",
        "20. Сонячний колектор",
        "21. Нічна потреба й передзаряд",
        "22. PCM і конструкція",
        "23. Автопідбір акумулятора",
        "24. Динамічна перевірка",
        "25. Теплообмінник і тракти",
        "26. Електрична частина",
        "27. Керування і спряжена модель",
        "28. Обладнання",
        "29. Показники й ексергія",
        "30. Оптимізація",
        "31. Експеримент і валідація",
        "32. Підсумок",
        "33. Експорт усіх результатів",
        "34. Цикл завантажень",
    ]
)

# ---------------------------------------------------------------------
# 1. ПРОДУКТ
# ---------------------------------------------------------------------
PRODUCT_WIDGET_DEFAULTS = {
    'wheat': {'initial_mass_kg': 30.0, 'layer_thickness_geometry_m': 0.030, 'stage14_air_velocity_m_s': 0.50, 's36_night_dry': False,
              's42_spread': 2.0, 'p30_design_sun': 0.5, 's36_night': 'Провітрювання', 'p30_vent_ach': 5.0, 'p30_vent_w': 10.0, 'p30_heat_cover': 99.9,
              'chamber_length_m': 1.50, 'chamber_width_m': 0.80, 'chamber_height_m': 1.50, 'tray_count': 5, 'tray_length_m': 1.20, 'tray_width_m': 0.60, 'tray_pitch_m': 0.20},
    # Яблука: мала автономна експериментальна установка (розміри й нічне провітрювання — припущення).
    'apple': {'initial_mass_kg': 3.0, 'layer_thickness_geometry_m': 0.005, 'stage14_air_velocity_m_s': 0.15, 's36_night_dry': False,
              's42_spread': 8.0, 'p30_heat_cover': 95.0, 'p30_design_sun': 0.8, 's36_night': 'Підігрів і провітрювання', 'p30_vent_ach': 80.0, 'p30_vent_w': 5.0,
              'chamber_length_m': 0.70, 'chamber_width_m': 0.50, 'chamber_height_m': 0.80, 'tray_count': 5, 'tray_length_m': 0.60, 'tray_width_m': 0.40, 'tray_pitch_m': 0.12,
              's42_a': [2, 3, 4]},
}
PRODUCT_STATE_PREFIXES = ('stage14_', 'stage20_', 'stage25_', 'stage15_mass', 'stage19_', 'stage24_', 'stage26_', 'stage27_', 'stage28_', 'stage29_', 'stage3', 'stage4', 's30_share', 's42_',
                          'coupled_', 'product_heating', 'evaporation_', 'drying_performance', 'heat_balance', 'heat_loss', 'heat_mass', 'recuperation_',
                          'air_heating', 'equilibrium_', 'required_moisture', 'cycle_', 'loads_', 'export_zip')


def product_changed():
    """Новий продукт: прибрати результати попереднього й поставити початкові значення полів."""
    for name in list(st.session_state.keys()):
        if str(name).startswith(PRODUCT_STATE_PREFIXES):
            del st.session_state[name]
    row = products.loc[products['product_name_uk'] == st.session_state['selected_product']].iloc[0]
    values = dict(PRODUCT_WIDGET_DEFAULTS[material_key(row)])
    for name, column in (('layer_thickness_geometry_m', 'layer_thickness_m'), ('stage14_air_velocity_m_s', 'recommended_air_velocity_m_s')):
        given = pd.to_numeric(pd.Series([row.get(column)]), errors='coerce').iloc[0]
        if pd.notna(given) and given > 0:
            values[name] = float(given)
    values['s42_t'] = [float(row['target_drying_temp_c'])]
    st.session_state.update(values)


with tab_product:
    st.subheader("Етапи 1–5. Вихідні дані продукту")

    col1, col2 = st.columns(2)

    with col1:
        selected_name = st.selectbox(
            "Продукт",
            products["product_name_uk"].tolist(),
            key="selected_product",
            on_change=product_changed,
        )

    with col2:
        initial_mass_kg = st.number_input(
            "Початкова маса продукту, кг",
            min_value=0.001,
            value=30.0,
            step=1.0,
            format="%.3f",
            key="initial_mass_kg",
        )

    product = products.loc[
        products["product_name_uk"] == selected_name
    ].iloc[0]

    MAT.clear()
    MAT.update(MATERIALS[material_key(product)])
    if MAT['key'] == 'wheat' and 'пшен' not in str(product["product_name_uk"]).lower():
        st.error('Для цього продукту в моделі немає кінетики сушіння. Далі використано формули пшениці, тому результати непридатні.')

    if MAT['key'] == 'apple' and str(product["data_status"]).strip().lower() == 'за літературою':
        st.info('Дані яблук уточнено за статтями й задано в програмі: 45 °C, скибки 5 мм, модель Midilli. Щоб узяти значення з Google Sheets, '
                'постав у рядку яблук статус «перевірено».')
    elif str(product["data_status"]).strip().lower() not in {
        "перевірено",
        "verified",
    }:
        st.warning(
            "Параметри продукту позначені як попередні. "
            "Перед використанням у дисертації їх потрібно підтвердити."
        )

    product_table = pd.DataFrame(
        {
            "Параметр": [
                "Форма продукту",
                "Основа вологості",
                "Початкова вологість, %",
                "Кінцева вологість, %",
                "Цільова температура сушіння, °C",
                "Робочий діапазон температур, °C",
                "Максимальна температура продукту, °C",
                "Нічний режим",
                "Запас до точки роси, °C",
                "Статус даних",
                "Джерело",
                "Посилання",
                "Примітка",
            ],
            "Значення": [
                product["product_form"],
                product["moisture_basis"],
                product["initial_moisture_pct"],
                product["final_moisture_pct"],
                product["target_drying_temp_c"],
                (
                    f"{product['working_temp_min_c']}–"
                    f"{product['working_temp_max_c']}"
                ),
                product["max_product_temp_c"],
                product["night_control_mode"],
                product["dew_point_margin_c"],
                product["data_status"],
                product["source_title"],
                product["source_url"],
                product["notes"],
            ],
        }
    )

    st.dataframe(
        product_table,
        use_container_width=True,
        hide_index=True,
    )

    balance = calculate_mass_balance(
        initial_mass_kg,
        float(product["initial_moisture_pct"]),
        float(product["final_moisture_pct"]),
    )

    st.session_state["mass_balance"] = balance

    m1, m2, m3 = st.columns(3)
    m1.metric(
        "Маса сухої речовини",
        f"{balance['dry_matter_kg']:.3f} кг",
    )
    m2.metric(
        "Маса води до видалення",
        f"{balance['water_to_remove_kg']:.3f} кг",
    )
    m3.metric(
        "Кінцева маса продукту",
        f"{balance['final_mass_kg']:.3f} кг",
    )

    balance_table = pd.DataFrame(
        {
            "Показник": [
                "Початкова маса продукту",
                "Маса сухої речовини",
                "Початкова маса води",
                "Кінцева маса води",
                "Розрахункова кінцева маса продукту",
                "Маса води, яку необхідно видалити",
                "Початковий вологовміст на сухій основі",
                "Кінцевий вологовміст на сухій основі",
            ],
            "Значення": [
                initial_mass_kg,
                balance["dry_matter_kg"],
                balance["initial_water_kg"],
                balance["final_water_kg"],
                balance["final_mass_kg"],
                balance["water_to_remove_kg"],
                balance["initial_dry_basis"],
                balance["final_dry_basis"],
            ],
            "Одиниця": [
                "кг",
                "кг",
                "кг",
                "кг",
                "кг",
                "кг",
                "кг води/кг сухої речовини",
                "кг води/кг сухої речовини",
            ],
        }
    )

    st.dataframe(
        balance_table,
        use_container_width=True,
        hide_index=True,
    )

    if st.button(
        "Оновити довідник із Google Sheets",
        key="refresh_products",
    ):
        st.cache_data.clear()
        st.rerun()


# ---------------------------------------------------------------------
# 2. ТРИВАЛІСТЬ І РЕЖИМИ
# ---------------------------------------------------------------------
with tab_process:
    st.subheader("Етапи 6–7. Тривалість процесу та денний/нічний режими")

    st.info(
        "Тривалість задавати не потрібно: програма сама рахує, скільки часу мине, "
        "доки всі завантаження висохнуть до кінцевої вологості. "
        "Задай лише початок, кількість завантажень і час на перезавантаження."
    )
    loads_slot = st.container()

    p1, p2, p3, p4 = st.columns(4)

    with p1:
        process_start_date = st.date_input(
            "Дата початку процесу",
            value=date(2025, 9, 1),
            key="process_start_date",
        )

    with p2:
        process_start_time = st.time_input(
            "Час початку процесу",
            value=time(8, 0),
            step=600,
            key="process_start_time",
        )

    with p3:
        loads_count = int(st.number_input(
            "Кількість завантажень", min_value=1, max_value=20, value=2, step=1, key="load_count",
        ))

    with p4:
        reload_hours = float(st.number_input(
            "Перезавантаження, год (припущення)", min_value=0.0, max_value=6.0, value=0.5, step=0.25, key="cycle_reload_h",
            help="Вивантажити суху партію й завантажити свіжу.",
        ))

    day_by_sun = st.radio(
        "Коли дозволено сушити", ["Автоматично за сонцем", "За годинником"], horizontal=True, key="day_rule",
        help="Колектор в обох випадках вмикається сам, коли дає корисну теплоту.",
    ) == "Автоматично за сонцем"

    r1, r2, r3 = st.columns(3)

    if day_by_sun:
        day_start_time, day_end_time = SunDay(
            float(r1.number_input("Сонце є від, Вт/м² (припущення)", min_value=10.0, max_value=400.0, value=50.0, step=10.0, key="day_sun_g",
                                  help="Сумарна опроміненість горизонтальної поверхні. На установці це показ датчика освітленості.")),
            float(r2.number_input("Сушити після сонця, год (припущення)", min_value=0.0, max_value=6.0, value=1.0, step=0.5, key="day_sun_tail",
                                  help="Використовує залишок теплоти бака. За довшого часу бак вистигає, і вранці сушіння починається пізніше.")),
        ), None
    else:
        day_start_time = r1.time_input(
            "Початок денного режиму",
            value=time(8, 0),
            step=600,
            key="day_start_time",
        )
        day_end_time = r2.time_input(
            "Завершення денного режиму",
            value=time(20, 0),
            step=600,
            key="day_end_time",
        )
    # Довжину ряду для однієї партії обирають до завантаження погоди, тому за сонцем для неї беруть звичайний день 08:00–20:00.
    span_start, span_end = (time(8, 0), time(20, 0)) if day_by_sun else (day_start_time, day_end_time)

    with r3:
        model_step_minutes = st.selectbox(
            "Часовий крок моделі, хв",
            options=[5, 10, 15, 30, 60],
            index=1,
            key="model_step_minutes",
        )

    if day_by_sun:
        st.caption("Денний режим починається й закінчується сам (формула 35.6), нічний — решту часу. "
                   "Обладнання підбирається за звичайний день 08:00–20:00.")

    advice_slot = st.container()

    # Ряд погоди для етапів 3–33 охоплює одну партію, ніч і наступний день; далі його подовжує розрахунок завантажень.
    process_duration_hours = process_auto_hours(
        datetime.combine(process_start_date, process_start_time), int(model_step_minutes), span_start, span_end,
        1.2 * process_batch_estimate_h(product, float(st.session_state.get("stage14_air_velocity_m_s", PRODUCT_WIDGET_DEFAULTS[MAT["key"]]["stage14_air_velocity_m_s"])),
                                       float(st.session_state.get("layer_thickness_geometry_m", PRODUCT_WIDGET_DEFAULTS[MAT["key"]]["layer_thickness_geometry_m"]))),
    )
    st.session_state["process_duration_hours"] = process_duration_hours

    # Для попереднього відображення часовий пояс ще не потрібний.
    # Використовуємо UTC як технічний tz; у вкладці NASA часова шкала
    # буде перебудована в часовому поясі координат користувача.
    preview_start = datetime.combine(
        process_start_date,
        process_start_time,
        tzinfo=ZoneInfo("UTC"),
    )

    try:
        preview_timeline = build_process_timeline(
            start_local=preview_start,
            duration_hours=process_duration_hours,
            step_minutes=model_step_minutes,
            day_start=span_start,
            day_end=span_end,
        )
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    preview_modes = sun_modes_loaded(preview_timeline, day_start_time)
    if preview_modes is not None:
        preview_timeline["operating_mode"] = preview_modes
    elif day_by_sun:
        st.caption("Межі дня з’являться після завантаження погоди у вкладці 3. Поки що показано попередній день 08:00–20:00.")

    preview_summary = summarize_process_timeline(
        preview_timeline,
        model_step_minutes,
    )

    process_end_preview = (
        preview_start
        + timedelta(hours=float(process_duration_hours))
    )

    s1, s2, s3, s4 = st.columns(4)
    s1.metric(
        "Розрахункових інтервалів",
        f"{preview_summary['intervals']}",
    )
    s2.metric(
        "Активний денний режим",
        f"{preview_summary['day_hours']:.1f} год",
    )
    s3.metric(
        "Нічний режим",
        f"{preview_summary['night_hours']:.1f} год",
    )
    s4.metric(
        "Крок моделі",
        f"{model_step_minutes} хв",
    )

    process_summary_table = pd.DataFrame(
        {
            "Параметр": [
                "Початок процесу",
                "Кінець ряду погоди для однієї партії",
                "Довжина цього ряду (обирає програма)",
                "Денний режим",
                "Як визначено",
                "Тривалість активного денного режиму",
                "Тривалість нічного режиму",
                "Кількість розрахункових інтервалів",
            ],
            "Значення": [
                f"{process_start_date} {process_start_time:%H:%M}",
                f"{process_end_preview.date()} {process_end_preview.time():%H:%M}",
                f"{process_duration_hours:.1f} год",
                day_windows_text(preview_timeline["operating_mode"]),
                "за годинником" if not day_by_sun else f"за сонцем: від {day_start_time.g_on:.0f} Вт/м² і ще {day_start_time.tail_h:g} год" if preview_modes is not None else "попередньо, погоди ще немає",
                f"{preview_summary['day_hours']:.1f} год",
                f"{preview_summary['night_hours']:.1f} год",
                preview_summary["intervals"],
            ],
        }
    )

    st.dataframe(
        process_summary_table,
        use_container_width=True,
        hide_index=True,
    )

    with st.expander("Показати часову шкалу режимів"):
        preview_display = preview_timeline.reset_index().copy()
        preview_display["time_local"] = (
            preview_display["time_local"]
            .dt.tz_localize(None)
        )
        preview_display = preview_display.rename(
            columns={
                "time_local": "Місцевий час",
                "operating_mode": "Режим",
                "is_daytime": "Денний режим",
                "elapsed_hours": "Час від початку, год",
            }
        )
        st.dataframe(
            preview_display,
            use_container_width=True,
            hide_index=True,
        )


# ---------------------------------------------------------------------
# 3. NASA POWER ТА 10-ХВИЛИННИЙ РЯД
# ---------------------------------------------------------------------
with tab_weather:
    st.subheader("Етап 8. Погодні часові ряди")

    c1, c2 = st.columns(2)

    with c1:
        latitude = st.number_input(
            "Широта, °",
            min_value=-90.0,
            max_value=90.0,
            value=50.446236,
            step=0.000001,
            format="%.6f",
            key="latitude",
        )

    with c2:
        longitude = st.number_input(
            "Довгота, °",
            min_value=-180.0,
            max_value=180.0,
            value=30.460662,
            step=0.000001,
            format="%.6f",
            key="longitude",
        )

    timezone_name = infer_timezone(latitude, longitude)

    start_local = combine_local_datetime(
        process_start_date,
        process_start_time,
        timezone_name,
    )
    end_local = start_local + timedelta(
        hours=float(process_duration_hours)
    )

    st.write(
        f"Визначений часовий пояс: `{timezone_name}`. "
        f"Розрахунковий інтервал: "
        f"**{start_local:%d.%m.%Y %H:%M} – {end_local:%d.%m.%Y %H:%M}**."
    )

    try:
        model_timeline = build_process_timeline(
            start_local=start_local,
            duration_hours=process_duration_hours,
            step_minutes=model_step_minutes,
            day_start=span_start,
            day_end=span_end,
        )
    except Exception as exc:
        st.error(str(exc))
        st.stop()

    model_summary = summarize_process_timeline(
        model_timeline,
        model_step_minutes,
    )

    n1, n2, n3 = st.columns(3)
    n1.metric(
        "Тривалість ряду",
        f"{process_duration_hours:.1f} год",
    )
    n2.metric(
        "Часовий крок моделі",
        f"{model_step_minutes} хв",
    )
    n3.metric(
        "Кількість інтервалів",
        f"{model_summary['intervals']}",
    )

    st.dataframe(
        pd.DataFrame(
            {
                "Код NASA POWER": list(NASA_PARAMETERS.keys()),
                "Параметр": list(NASA_PARAMETERS.values()),
            }
        ),
        use_container_width=True,
        hide_index=True,
    )

    st.caption(
        "NASA POWER надає погодинні середні значення. "
        "У моделі сонячні показники поширюються на 10-хвилинні "
        "інтервали відповідної години без створення штучних піків; "
        "температура, відносна вологість, точка роси, вітер і тиск "
        "лінійно інтерполюються між сусідніми погодинними значеннями."
    )

    if st.button(
        "Завантажити NASA POWER і сформувати ряд моделі",
        type="primary",
        use_container_width=True,
        key="load_nasa",
    ):
        with st.spinner("Отримання та опрацювання даних NASA POWER..."):
            try:
                nasa_hourly, status, request_url, parameter_metadata = (
                    fetch_nasa_power(
                        latitude=latitude,
                        longitude=longitude,
                        start_local_iso=start_local.isoformat(),
                        end_local_iso=end_local.isoformat(),
                        timezone_name=timezone_name,
                    )
                )

                weather_model = build_10min_weather(
                    nasa_hourly=nasa_hourly,
                    timeline=model_timeline,
                )
                weather_model["operating_mode"] = day_names(day_flags(weather_model.index, nasa_hourly, day_start_time, day_end_time))

            except Exception as exc:
                st.error(str(exc))
            else:
                st.session_state["nasa_hourly"] = nasa_hourly
                st.session_state["weather_model"] = weather_model
                st.session_state["nasa_status"] = status
                st.session_state["nasa_request_url"] = request_url
                st.session_state["nasa_parameter_metadata"] = (
                    parameter_metadata
                )
                st.session_state["weather_timezone"] = timezone_name
                st.session_state["weather_day_rule"] = repr((day_start_time, day_end_time))

    if "weather_model" in st.session_state:
        nasa_hourly = st.session_state["nasa_hourly"]
        weather_model = st.session_state["weather_model"]

        if len(weather_model) != len(model_timeline):
            st.warning("Програма змінила довжину ряду погоди. Натисни «Завантажити NASA POWER» ще раз і повтори етапи 20, 25–29.")
        elif st.session_state.get("weather_day_rule") != repr((day_start_time, day_end_time)):
            st.warning("Межі денного режиму змінено. Натисни «Завантажити NASA POWER» ще раз і повтори етапи 20, 25–29.")

        st.success(
            st.session_state["nasa_status"]
            + f" Сформовано {len(weather_model)} "
            f"розрахункових інтервалів по {model_step_minutes} хв."
        )

        st.markdown("#### Погодинні вихідні дані NASA POWER")
        st.dataframe(
            nasa_hourly,
            use_container_width=True,
        )

        st.markdown("#### Часовий ряд математичної моделі")
        st.dataframe(
            weather_model,
            use_container_width=True,
        )

        st.markdown("#### Сонячне випромінювання")
        st.line_chart(
            weather_model[
                [
                    "ALLSKY_SFC_SW_DWN",
                    "ALLSKY_SFC_SW_DNI",
                    "ALLSKY_SFC_SW_DIFF",
                ]
            ].rename(
                columns={
                    "ALLSKY_SFC_SW_DWN": "GHI — сумарна горизонтальна опроміненість, Вт/м²",
                    "ALLSKY_SFC_SW_DNI": "DNI — пряма нормальна опроміненість, Вт/м²",
                    "ALLSKY_SFC_SW_DIFF": "DHI — розсіяна горизонтальна опроміненість, Вт/м²",
                }
            ),
            use_container_width=True,
        )

        st.markdown("#### Температура зовнішнього повітря")
        st.line_chart(
            weather_model[["T2M", "T2MDEW"]].rename(
                columns={
                    "T2M": "Температура повітря Tзовн, °C",
                    "T2MDEW": "Температура точки роси Tdp,NASA, °C",
                }
            ),
            use_container_width=True,
        )

        st.markdown("#### Відносна вологість зовнішнього повітря")
        st.line_chart(
            weather_model[["RH2M"]].rename(
                columns={"RH2M": "Відносна вологість RHзовн, %"}
            ),
            use_container_width=True,
        )

        with st.expander("Метадані та адреса запиту NASA POWER"):
            st.code(st.session_state["nasa_request_url"])
            metadata = st.session_state.get(
                "nasa_parameter_metadata",
                {},
            )
            if metadata:
                metadata_rows = []
                for code, meta in metadata.items():
                    if isinstance(meta, dict):
                        metadata_rows.append(
                            {
                                "Код": code,
                                "Назва": meta.get("longname", ""),
                                "Одиниця": meta.get("units", ""),
                            }
                        )
                if metadata_rows:
                    st.dataframe(
                        pd.DataFrame(metadata_rows),
                        use_container_width=True,
                        hide_index=True,
                    )

        d1, d2 = st.columns(2)

        with d1:
            st.download_button(
                "Завантажити погодинні дані NASA POWER",
                data=dataframe_to_csv_bytes(nasa_hourly),
                file_name="nasa_power_hourly.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_nasa_hourly",
            )

        with d2:
            st.download_button(
                "Завантажити часовий ряд моделі",
                data=dataframe_to_csv_bytes(weather_model),
                file_name=(
                    f"weather_model_{model_step_minutes}min.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_weather_model",
            )

# ---------------------------------------------------------------------
# 4. СТАН ЗОВНІШНЬОГО ВОЛОГОГО ПОВІТРЯ
# ---------------------------------------------------------------------
with tab_psychro:
    st.subheader("Етап 9. Стан зовнішнього вологого повітря")

    st.write(
        "Розрахунок виконується для кожного часового інтервалу моделі "
        "за температурою зовнішнього повітря `T2M`, відносною вологістю "
        "`RH2M` та атмосферним тиском `PS`."
    )

    st.markdown(
        """
        Визначаються:
        - тиск насиченої водяної пари;
        - парціальний тиск водяної пари;
        - вологовміст повітря;
        - ентальпія вологого повітря;
        - температура точки роси;
        - густина вологого повітря;
        - питомий об'єм на 1 кг сухого повітря.
        """
    )

    if "weather_model" not in st.session_state:
        st.warning(
            "Спочатку відкрийте вкладку «Погодні дані NASA POWER» "
            "та натисніть «Завантажити NASA POWER і сформувати ряд моделі»."
        )
    else:
        weather_model = st.session_state["weather_model"]

        try:
            psychro_df = calculate_psychrometric_state(
                weather_model
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state["psychro_model"] = psychro_df

            psychro_summary = summarize_psychrometrics(
                psychro_df
            )

            st.markdown("#### Підсумкові психрометричні показники")
            st.dataframe(
                psychro_summary.style.format(
                    {"Значення": "{:.4f}"}
                ),
                use_container_width=True,
                hide_index=True,
            )

            p1, p2, p3, p4 = st.columns(4)

            p1.metric(
                "Середній вологовміст",
                (
                    f"{psychro_df['humidity_ratio_g_kg'].mean():.2f} "
                    "г/кг с.п."
                ),
            )

            p2.metric(
                "Середня ентальпія",
                (
                    f"{psychro_df['enthalpy_kj_kg_da'].mean():.2f} "
                    "кДж/кг с.п."
                ),
            )

            p3.metric(
                "Мін. точка роси",
                f"{psychro_df['dew_point_calc_c'].min():.2f} °C",
            )

            p4.metric(
                "Макс. точка роси",
                f"{psychro_df['dew_point_calc_c'].max():.2f} °C",
            )

            st.markdown("#### Часовий ряд стану зовнішнього повітря")

            display_columns = [
                "operating_mode",
                "T2M",
                "RH2M",
                "PS",
                "p_ws_kpa",
                "p_v_kpa",
                "humidity_ratio_g_kg",
                "enthalpy_kj_kg_da",
                "dew_point_calc_c",
                "T2MDEW",
                "dew_point_error_c",
                "moist_air_density_kg_m3",
                "specific_volume_m3_kg_da",
            ]

            existing_columns = [
                column
                for column in display_columns
                if column in psychro_df.columns
            ]

            psychro_display = psychro_df[existing_columns].copy().rename(
                columns={
                    "operating_mode": "Режим",
                    "T2M": "Температура зовнішнього повітря Tзовн, °C",
                    "RH2M": "Відносна вологість RHзовн, %",
                    "PS": "Атмосферний тиск p, кПа",
                    "p_ws_kpa": "Тиск насиченої пари pws, кПа",
                    "p_v_kpa": "Парціальний тиск водяної пари pv, кПа",
                    "humidity_ratio_g_kg": "Вологовміст dзовн, г/кг с.п.",
                    "enthalpy_kj_kg_da": "Ентальпія hзовн, кДж/кг с.п.",
                    "dew_point_calc_c": "Розрахована точка роси Tdp, °C",
                    "T2MDEW": "Точка роси NASA POWER Tdp,NASA, °C",
                    "dew_point_error_c": "Різниця точок роси ΔTdp, °C",
                    "moist_air_density_kg_m3": "Густина вологого повітря ρпов, кг/м³",
                    "specific_volume_m3_kg_da": "Питомий об’єм vпов, м³/кг с.п.",
                }
            )

            st.dataframe(
                psychro_display,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown("#### Вологовміст зовнішнього повітря")
            st.line_chart(
                psychro_df[["humidity_ratio_g_kg"]].rename(
                    columns={"humidity_ratio_g_kg": "Вологовміст dзовн, г/кг с.п."}
                ),
                use_container_width=True,
            )

            st.markdown("#### Ентальпія зовнішнього вологого повітря")
            st.line_chart(
                psychro_df[["enthalpy_kj_kg_da"]].rename(
                    columns={"enthalpy_kj_kg_da": "Ентальпія hзовн, кДж/кг с.п."}
                ),
                use_container_width=True,
            )

            st.markdown("#### Точка роси: розрахунок і NASA POWER")

            dew_chart = pd.DataFrame(index=psychro_df.index)
            dew_chart["Розрахована точка роси Tdp, °C"] = psychro_df["dew_point_calc_c"]
            if "T2MDEW" in psychro_df.columns:
                dew_chart["Точка роси NASA POWER Tdp,NASA, °C"] = psychro_df["T2MDEW"]

            st.line_chart(
                dew_chart,
                use_container_width=True,
            )

            if "dew_point_abs_error_c" in psychro_df.columns:
                mean_dew_error = (
                    psychro_df["dew_point_abs_error_c"].mean()
                )
                max_dew_error = (
                    psychro_df["dew_point_abs_error_c"].max()
                )

                st.info(
                    "Контрольний розрахунок точки роси: "
                    f"середнє абсолютне відхилення від `T2MDEW` NASA POWER "
                    f"становить {mean_dew_error:.3f} °C, "
                    f"максимальне — {max_dew_error:.3f} °C."
                )

            st.download_button(
                "Завантажити часовий ряд із психрометричними параметрами",
                data=dataframe_to_csv_bytes(psychro_df),
                file_name="weather_psychrometrics.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_psychrometrics",
            )

# ---------------------------------------------------------------------
# 5. ПОТРІБНА ШВИДКІСТЬ ВИДАЛЕННЯ ВОДИ
# ---------------------------------------------------------------------
with tab_removal:
    st.subheader("Етап 10. Визначення потрібної швидкості видалення води")

    st.info(
        "Тут визначається цільова середня швидкість, необхідна для "
        "видалення заданої маси води за сумарний час активного денного "
        "сушіння. Це ще не фактична кінетика сушіння."
    )

    current_product = products.loc[
        products["product_name_uk"] == selected_name
    ].iloc[0]

    current_balance = calculate_mass_balance(
        initial_mass_kg,
        float(current_product["initial_moisture_pct"]),
        float(current_product["final_moisture_pct"]),
    )

    removal_start = datetime.combine(
        process_start_date,
        process_start_time,
        tzinfo=ZoneInfo("UTC"),
    )

    try:
        removal_timeline = build_process_timeline(
            start_local=removal_start,
            duration_hours=process_duration_hours,
            step_minutes=model_step_minutes,
            day_start=span_start,
            day_end=span_end,
        )

        removal_modes = sun_modes_loaded(removal_timeline, day_start_time)
        if removal_modes is not None:
            removal_timeline["operating_mode"] = removal_modes

        removal_profile, removal_summary = (
            calculate_required_moisture_removal_profile(
                timeline=removal_timeline,
                water_to_remove_kg=current_balance["water_to_remove_kg"],
                dry_matter_kg=current_balance["dry_matter_kg"],
                initial_water_kg=current_balance["initial_water_kg"],
                step_minutes=model_step_minutes,
            )
        )
    except Exception as exc:
        st.error(str(exc))
    else:
        st.session_state["required_moisture_removal_profile"] = (
            removal_profile
        )

        r1, r2, r3, r4 = st.columns(4)

        r1.metric(
            "Вода до видалення",
            f"{current_balance['water_to_remove_kg']:.3f} кг",
        )
        r2.metric(
            "Активне сушіння",
            f"{removal_summary['active_hours']:.1f} год",
        )
        r3.metric(
            "Потрібна середня швидкість",
            f"{removal_summary['average_required_rate_kg_h']:.4f} кг/год",
        )
        r4.metric(
            f"За {model_step_minutes} хв",
            f"{removal_summary['water_per_active_interval_g']:.2f} г",
        )

        st.markdown("#### Розрахункова залежність")

        st.markdown("**Формула 10.1 — середня потрібна швидкість видалення вологи**")

        st.latex(
            r"\overline{\dot m}_{\mathrm{вид}}"
            r"=\frac{m_{\mathrm{вид}}}{\tau_{\mathrm{актив}}}"
        )

        st.markdown("**Підстановка розрахункових значень у формулу 10.1**")

        st.latex(
            rf"\overline{{\dot m}}_{{\mathrm{{вид}}}}"
            rf"=\frac{{{current_balance['water_to_remove_kg']:.4f}}}"
            rf"{{{removal_summary['active_hours']:.2f}}}"
            rf"={removal_summary['average_required_rate_kg_h']:.5f}"
            rf"\ \mathrm{{кг/год}}"
        )

        st.caption(
            "Позначення: mвид — маса води, яку потрібно видалити, кг; τактив — сумарний активний час, год; "
            "ṁвид — середня потрібна швидкість видалення води, кг/год."
        )

        summary_table = summarize_required_moisture_removal(
            water_to_remove_kg=current_balance["water_to_remove_kg"],
            step_minutes=model_step_minutes,
            summary=removal_summary,
        )

        st.dataframe(
            summary_table.style.format({"Значення": "{:.5f}"}),
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Цільова часова траєкторія")

        columns = [
            "operating_mode",
            "elapsed_hours",
            "required_moisture_removal_rate_kg_h",
            "target_water_removed_interval_kg",
            "target_cumulative_water_removed_kg",
            "target_water_remaining_kg",
            "target_product_mass_kg",
            "target_product_moisture_wb_pct",
            "target_product_moisture_db_kg_kg",
        ]

        removal_display = removal_profile[columns].copy().rename(
            columns={
                "operating_mode": "Режим",
                "elapsed_hours": "Час від початку, год",
                "required_moisture_removal_rate_kg_h": "Потрібна швидкість видалення води ṁвид, кг/год",
                "target_water_removed_interval_kg": "Вода за інтервал Δmвид, кг",
                "target_cumulative_water_removed_kg": "Накопичено видаленої води mвид,Σ, кг",
                "target_water_remaining_kg": "Вода у продукті mв, кг",
                "target_product_mass_kg": "Маса продукту mпрод, кг",
                "target_product_moisture_wb_pct": "Вологість W, % в.б.",
                "target_product_moisture_db_kg_kg": "Вологовміст X, кг/кг с.р.",
            }
        )
        st.dataframe(
            removal_display,
            use_container_width=True,
            hide_index=True,
        )

        st.markdown("#### Цільова швидкість видалення води")
        st.line_chart(
            removal_profile[
                ["required_moisture_removal_rate_kg_h"]
            ].rename(
                columns={
                    "required_moisture_removal_rate_kg_h":
                    "Потрібна швидкість видалення води ṁвид, кг/год"
                }
            ),
            use_container_width=True,
        )

        st.markdown("#### Цільове зниження вологості продукту")
        st.line_chart(
            removal_profile[
                ["target_product_moisture_wb_pct"]
            ].rename(
                columns={
                    "target_product_moisture_wb_pct":
                    "Цільова вологість продукту Wціль, % в.б."
                }
            ),
            use_container_width=True,
        )

        st.warning(
            "Ця траєкторія є цільовою: прийнято рівномірне видалення "
            "води у денному режимі та нульове — у нічному. Реальна "
            "швидкість сушіння надалі повинна визначатися кінетичною "
            "моделлю або експериментально."
        )

        st.download_button(
            "Завантажити цільовий профіль видалення води",
            data=dataframe_to_csv_bytes(removal_profile),
            file_name="required_moisture_removal_profile.csv",
            mime="text/csv",
            use_container_width=True,
            key="download_required_moisture_removal",
        )


# ---------------------------------------------------------------------
# 6. ГЕОМЕТРІЯ СУШИЛЬНОЇ КАМЕРИ І ШАРУ ПРОДУКТУ
# ---------------------------------------------------------------------
with tab_geometry:
    st.subheader(
        "Етап 11. Геометричні параметри сушильної камери "
        "та параметри шару продукту"
    )

    st.info(
        "На цьому етапі задається лише геометрія установки і шару "
        "продукту. Витрата сушильного агента, стан повітря на виході "
        "та фактична швидкість сушіння поки не визначаються."
    )

    st.markdown("#### Геометрія сушильної камери")

    g1, g2, g3 = st.columns(3)

    with g1:
        chamber_length_m = st.number_input(
            "Внутрішня довжина камери, м",
            min_value=0.10,
            value=1.50,
            step=0.05,
            format="%.3f",
            key="chamber_length_m",
        )

    with g2:
        chamber_width_m = st.number_input(
            "Внутрішня ширина камери, м",
            min_value=0.10,
            value=0.80,
            step=0.05,
            format="%.3f",
            key="chamber_width_m",
        )

    with g3:
        chamber_height_m = st.number_input(
            "Внутрішня висота камери, м",
            min_value=0.10,
            value=1.50,
            step=0.05,
            format="%.3f",
            key="chamber_height_m",
        )

    airflow_direction = st.selectbox(
        "Напрям основного потоку сушильного агента",
        options=[
            "Уздовж довжини камери",
            "Уздовж ширини камери",
            "Вертикально",
        ],
        index=0,
        key="airflow_direction",
    )

    st.markdown("#### Лотки та шар продукту")

    t1, t2, t3 = st.columns(3)

    with t1:
        tray_count = st.number_input(
            "Кількість лотків (ярусів)",
            min_value=1,
            value=5,
            step=1,
            key="tray_count",
        )

    with t2:
        tray_length_m = st.number_input(
            "Корисна довжина одного лотка, м",
            min_value=0.05,
            value=1.20,
            step=0.05,
            format="%.3f",
            key="tray_length_m",
        )

    with t3:
        tray_width_m = st.number_input(
            "Корисна ширина одного лотка, м",
            min_value=0.05,
            value=0.60,
            step=0.05,
            format="%.3f",
            key="tray_width_m",
        )

    # Якщо в Google Sheets для вибраного продукту є рекомендована
    # товщина шару, використовуємо її лише як початкове значення поля.
    sheet_layer_thickness = None
    if "layer_thickness_m" in current_product.index:
        try:
            value = float(current_product["layer_thickness_m"])
            if pd.notna(value) and value > 0:
                sheet_layer_thickness = value
        except (TypeError, ValueError):
            sheet_layer_thickness = None

    default_layer_thickness_m = (
        sheet_layer_thickness
        if sheet_layer_thickness is not None
        else 0.030
    )

    l1, l2 = st.columns(2)

    with l1:
        layer_thickness_m = st.number_input(
            "Товщина шару продукту на лотку, м" if MAT['key'] == 'wheat' else "Товщина скибки, м",
            min_value=0.001,
            value=float(default_layer_thickness_m),
            step=0.005,
            format="%.3f",
            key="layer_thickness_geometry_m",
        )
        if MAT['key'] == 'apple':
            MAT['slice_mm'] = 1000.0 * float(layer_thickness_m)

    with l2:
        tray_pitch_m = st.number_input(
            "Вертикальний крок між ярусами, м",
            min_value=0.01,
            value=0.20,
            step=0.01,
            format="%.3f",
            key="tray_pitch_m",
        )

    if MAT['key'] == 'apple':
        cover11 = float(initial_mass_kg) / (MAT['rho'] * float(layer_thickness_m) * float(tray_count) * float(tray_length_m) * float(tray_width_m))
        limit11 = 0.90 * float(initial_mass_kg) / cover11
        (st.error if cover11 > 0.90 else st.info)(
            f"Скибки лежать в один шар і закривають {100 * cover11:.0f} % площі лотків (не більше 90 %). На ці лотки вміщується до {limit11:.1f} кг яблук. "
            'Густина свіжих яблук 840 кг/м³ — припущення.')
        if not 2.0 <= MAT['slice_mm'] <= 6.0:
            st.warning('Товщина скибки поза дослідами 2–6 мм: час сушіння є екстраполяцією.')

    reference_bulk_density = None

    if "bulk_density_kg_m3" in current_product.index:
        try:
            bulk_value = float(
                current_product["bulk_density_kg_m3"]
            )
            if pd.notna(bulk_value) and bulk_value > 0:
                reference_bulk_density = bulk_value
        except (TypeError, ValueError):
            reference_bulk_density = None

    if reference_bulk_density is None:
        st.caption(
            "Довідкова насипна густина для вибраного продукту "
            "у Google Sheets не задана. Геометрія буде розрахована "
            "без порівняння з довідковою насипною густиною."
        )
    else:
        st.write(
            "Довідкова насипна густина з Google Sheets: "
            f"**{reference_bulk_density:.1f} кг/м³**."
        )

    try:
        geometry = calculate_dryer_geometry(
            product_mass_kg=float(initial_mass_kg),
            chamber_length_m=float(chamber_length_m),
            chamber_width_m=float(chamber_width_m),
            chamber_height_m=float(chamber_height_m),
            tray_count=int(tray_count),
            tray_length_m=float(tray_length_m),
            tray_width_m=float(tray_width_m),
            layer_thickness_m=float(layer_thickness_m),
            tray_pitch_m=float(tray_pitch_m),
            airflow_direction=airflow_direction,
            reference_bulk_density_kg_m3=(
                reference_bulk_density
            ),
        )
    except Exception as exc:
        st.error(str(exc))
    else:
        st.session_state["dryer_geometry"] = geometry

        st.markdown("#### Розраховані геометричні параметри")

        m1, m2, m3, m4 = st.columns(4)

        m1.metric(
            "Об'єм камери",
            f"{geometry['chamber_volume_m3']:.3f} м³",
        )

        m2.metric(
            "Сумарна площа сушіння",
            f"{geometry['total_drying_area_m2']:.3f} м²",
        )

        m3.metric(
            "Питоме завантаження",
            f"{geometry['specific_loading_kg_m2']:.2f} кг/м²",
        )

        m4.metric(
            "Геометрична площа перерізу потоку",
            f"{geometry['gross_flow_area_m2']:.3f} м²",
        )

        geometry_table = pd.DataFrame(
            {
                "Параметр": [
                    "Об'єм сушильної камери",
                    "Площа одного лотка",
                    "Сумарна корисна площа сушіння",
                    "Сумарний геометричний об'єм шару продукту",
                    "Питоме завантаження площі сушіння",
                    "Розрахункова об'ємна щільність завантаження",
                    "Частка об'єму шару від об'єму камери",
                    "Геометрична площа поперечного перерізу потоку",
                    "Довжина шляху основного потоку",
                    "Орієнтовна висота пакета ярусів",
                ],
                "Значення": [
                    geometry["chamber_volume_m3"],
                    geometry["tray_area_m2"],
                    geometry["total_drying_area_m2"],
                    geometry["product_layer_volume_m3"],
                    geometry["specific_loading_kg_m2"],
                    geometry["calculated_bulk_loading_kg_m3"],
                    geometry["chamber_fill_fraction_pct"],
                    geometry["gross_flow_area_m2"],
                    geometry["flow_path_length_m"],
                    geometry["required_stack_height_m"],
                ],
                "Одиниця": [
                    "м³",
                    "м²",
                    "м²",
                    "м³",
                    "кг/м²",
                    "кг/м³",
                    "%",
                    "м²",
                    "м",
                    "м",
                ],
            }
        )

        st.dataframe(
            geometry_table.style.format(
                {"Значення": "{:.4f}"}
            ),
            use_container_width=True,
            hide_index=True,
        )

        if not geometry["tray_fits_in_plan"]:
            st.error(
                "Корисні розміри лотка перевищують внутрішні "
                "розміри камери у плані."
            )
        else:
            st.success(
                "Корисні розміри лотка не перевищують внутрішні "
                "розміри камери у плані."
            )

        if not geometry["stack_fits_height"]:
            st.warning(
                "За заданим кроком між ярусами пакет лотків "
                "перевищує внутрішню висоту камери. Перевірте "
                "кількість ярусів або їх крок."
            )

        if (
            geometry[
                "required_layer_thickness_from_reference_m"
            ]
            is not None
        ):
            st.markdown(
                "#### Перевірка за довідковою насипною густиною"
            )

            st.write(
                "Товщина шару, яка відповідала б заданій масі, "
                "сумарній площі сушіння та довідковій насипній "
                "густині:"
            )

            st.markdown("**Формула 11.1 — товщина шару за насипною густиною**")

            st.latex(
                r"\delta_{\mathrm{розр}}"
                r"=\frac{m_0}{\rho_{\mathrm{нас}}A_{\mathrm{суш}}}"
            )

            st.metric(
                "Розрахункова товщина шару за ρнас",
                (
                    f"{geometry['required_layer_thickness_from_reference_m']:.4f} "
                    "м"
                ),
            )

            st.caption(
                "Це контроль узгодженості введених геометричних "
                "параметрів, а не автоматична заміна введеної "
                "користувачем товщини шару."
            )

        st.markdown("#### Основні геометричні залежності")

        st.markdown("**Формула 11.2 — об’єм сушильної камери**")

        st.latex(
            r"V_{\mathrm{кам}}=L_{\mathrm{кам}}"
            r"B_{\mathrm{кам}}H_{\mathrm{кам}}"
        )

        st.markdown("**Формула 11.3 — сумарна площа сушіння**")

        st.latex(
            r"A_{\mathrm{суш}}=n_{\mathrm{лот}}"
            r"L_{\mathrm{лот}}B_{\mathrm{лот}}"
        )

        st.markdown("**Формула 11.4 — об’єм шару продукту**")

        st.latex(
            r"V_{\mathrm{ш}}=A_{\mathrm{суш}}\delta_{\mathrm{ш}}"
        )

        st.markdown("**Формула 11.5 — питоме масове завантаження площі**")

        st.latex(
            r"q_A=\frac{m_0}{A_{\mathrm{суш}}}"
        )

        st.caption(
            "Позначення: Vкам — об’єм камери, м³; Lкам, Bкам, Hкам — габарити камери, м; Aсуш — сумарна площа сушіння, м²; "
            "nлот — кількість лотків; Lлот, Bлот — габарити лотка, м; Vш — об’єм шару, м³; δш — товщина шару, м; "
            "qA — питоме масове завантаження, кг/м²; m₀ — початкова маса продукту, кг."
        )


# ---------------------------------------------------------------------
# 7. КІНЕТИЧНА МОДЕЛЬ СУШІННЯ
# ---------------------------------------------------------------------
with tab_kinetics:
    st.subheader(
        "Етап 12. Вибір і обґрунтування кінетичної моделі сушіння"
    )

    if MAT['key'] == 'apple':
        st.info('Для яблук використано модель Midilli et al. за дослідами Meisami-asl, Rafiee et al. (2009), сорт Golab. Модель Page із коефіцієнтами пшениці для яблук не застосовується.')
        st.markdown('#### Прийнята модель')
        st.markdown('**Формула 12.1я — модель Midilli et al.**')
        st.latex(r'MR=a\exp\left(-k\,t^n\right)+b\,t')
        st.markdown('**Формула 12.2я — безрозмірне відношення вологовмісту**')
        st.latex(r'MR=\frac{X-X_{\mathrm{e}}}{X_0-X_{\mathrm{e}}}')
        st.markdown('**Формула 12.3я — узагальнена форма для змінних умов**')
        st.latex(r'MR=\exp\left[-\left(t/\tau\right)^n\right]-0{,}00205\,t/\tau,\qquad a=1,\quad k=\tau^{-n},\quad b=-0{,}00205/\tau')
        st.markdown('**Формула 12.4я — характерний час сушіння, хв**')
        st.latex(r'\tau=148{,}5\,\exp\left[\frac{26260}{8{,}314}\left(\frac{1}{T+273{,}15}-\frac{1}{323{,}15}\right)\right]v^{-0{,}091}\left(\frac{\delta}{5}\right)^{1{,}054}\left[\max\left(1;\frac{RH}{20}\right)\right]^{0{,}53}')
        st.markdown('**Формула 12.5я — показник n**')
        st.latex(r'n=1{,}023-0{,}122\ln\frac{\delta}{5}+0{,}0489\,\frac{T-50}{10}')
        st.caption('Позначення: t — час, хв; T — температура повітря, °C; v — швидкість повітря, м/с; δ — початкова товщина скибки, мм; RH — відносна вологість повітря, %; '
                   'X, X₀, Xₑ — поточний, початковий і рівноважний вологовміст, кг води/кг сухої речовини.')
        st.markdown('#### Звідки коефіцієнти')
        st.dataframe(pd.DataFrame([
            ('Структура моделі', 'Midilli et al. — найкраща з 14 моделей', 'Meisami-asl, Rafiee et al., 2009, CIGR Ejournal, XI, 1185'),
            ('Вплив T, v, δ', 'Власна регресія за 45 наборами констант: R² = 0,991, RMSE = 0,026; час до MR = 0,1 — середня похибка 6 %, найбільша 19 %', 'Там само, табл. 4 (40–80 °C; 0,5–2 м/с; 2, 4, 6 мм)'),
            ('Вплив RH', 'Власна регресія за 12 наборами констант: τ ~ RH^0,53, R² = 0,983', 'Toujani et al., 2012, J. Food Sci. Eng., 2, 314–325, табл. 6 (RH 20–40 %)'),
            ('Коефіцієнт a', 'a = 1 з умови MR(0) = 1; у дослідах 0,97–1,01', 'Meisami-asl, Rafiee et al., 2009'),
        ], columns=['Складник', 'Що прийнято', 'Джерело']), use_container_width=True, hide_index=True)
        st.markdown('#### Незалежна перевірка')
        st.dataframe(pd.DataFrame([
            ('Royen et al., 2020: 6 мм, 40 °C, 0,6 м/с, до 20 % w.b.', '13,3 год', '14,1 год'),
            ('Royen et al., 2020: 6 мм, 45 °C, 0,6 м/с, до 20 % w.b.', '11,1 год', '11,7 год'),
            ('Royen et al., 2020: 6 мм, 50 °C, 0,6 м/с, до 20 % w.b.', '9,0 год', '9,8 год'),
            ('Beigi, 2016: 4 мм, 50 °C, 1 м/с, до 10 % w.b.', '3,8 год', '6,5 год'),
            ('Енергія активації: Toujani et al., 2012; Dajbych et al., 2026', '24–36 кДж/моль', '26,3 кДж/моль'),
        ], columns=['Дослід', 'Виміряно', 'Модель']), use_container_width=True, hide_index=True)
        st.warning('Різні сорти сохнуть з різною швидкістю: у Beigi (2016) яблука висохли в 1,7 раза швидше за розрахунок. Час у моделі ближчий до повільнішого випадку. '
                   'RH у дослідах Golab не наведено, тому вплив RH враховано лише вище 20 % (припущення). Нижче 40 °C і 0,5 м/с значення є екстраполяцією.')
        st.session_state['kinetic_model_definition'] = {
            'model_name': 'Midilli et al.', 'model_equation': 'MR = exp(-(t/tau)**n) - 0.00205*t/tau', 'moisture_ratio_equation': 'MR = (X - Xe) / (X0 - Xe)',
            'k_equation': 'k = tau**(-n); tau = 148.5*exp(26260/8.314*(1/(T+273.15)-1/323.15))*v**(-0.091)*(d/5)**1.054*max(1, RH/20)**0.53',
            'n': 'n = 1.023 - 0.122*ln(d/5) + 0.0489*(T-50)/10', 'equilibrium_moisture_Xe': 'Modified Oswin, stage 13 (Toujani et al., 2012)',
            'parameter_status': 'Regression on Meisami-asl, Rafiee et al. (2009), Table 4.'}
    else:
        st.info(
            "Для пшениці cv. 'Pionier' використовується узагальнена "
            "модель Page за Ramaj et al. (2021). Показник n є сталим, "
            "а коефіцієнт k визначається через температуру, відносну "
            "вологість і швидкість сушильного агента."
        )

        st.markdown("#### Прийнята модель")

        st.success(
            "Для базової моделі сушіння зерна пшениці приймається "
            "напівемпірична модель Page."
        )

        st.markdown("**Формула 12.1 — рівняння Page**")

        st.latex(
            r"MR=\exp\left(-k\,t^n\right)"
        )

        st.markdown("**Формула 12.2 — безрозмірне відношення вологовмісту**")

        st.latex(
            r"MR="
            r"\frac{X-X_{\mathrm{e}}}"
            r"{X_0-X_{\mathrm{e}}}"
        )

        st.markdown("**Формула 12.3 — коефіцієнт швидкості сушіння Page**")

        st.latex(
            r"k=2.8\cdot10^{-3}"
            r"\exp(0.059T)"
            r"RH^{-0.139}"
            r"v^{0.025}"
        )

        st.markdown("**Формула 12.4 — показник ступеня Page**")

        st.latex(r"n=0.784")

        st.markdown("де:")

        st.markdown(
            r"""
- \(MR\) — безрозмірне відношення вологовмісту;
- \(X\) — поточний вологовміст продукту на сухій основі, кг води/кг сухої речовини;
- \(X_0\) — початковий вологовміст продукту на сухій основі, кг води/кг сухої речовини;
- \(X_{\mathrm{e}}\) — рівноважний вологовміст продукту, кг води/кг сухої речовини;
- \(t\) — час сушіння;
- \(k\) — коефіцієнт швидкості сушіння;
- \(n\) — безрозмірний показник моделі Page.
        """
        )

        st.markdown("#### Чому вибрано модель Page")

        justification = pd.DataFrame(
            {
                "Джерело": [
                    (
                        "Ramaj et al., 2021, "
                        "Drying Kinetics of Wheat "
                        "(Triticum aestivum L., cv. 'Pionier')"
                    ),
                    (
                        "Goneli et al., 2007, "
                        "Mathematical Modelling of Thin-Layer "
                        "Drying Kinetics of Wheat"
                    ),
                ],
                "Умови дослідження": [
                    (
                        "T = 10–50 °C; RH = 20–60 %; "
                        "v = 0,15–1,00 м/с"
                    ),
                    (
                        "T = 35–55 °C; RH ≈ 55 %"
                    ),
                ],
                "Висновок щодо моделі": [
                    (
                        "Page показала сприятливу точність опису "
                        "експериментальних кривих сушіння пшениці."
                    ),
                    (
                        "Серед досліджених тонкошарових моделей "
                        "найкраще узгодження отримано для Page."
                    ),
                ],
            }
        )

        st.dataframe(
            justification,
            use_container_width=True,
            hide_index=True,
        )

        st.caption(
            "Робочий температурний діапазон нашої моделі 35–45 °C "
            "потрапляє в межі температур, досліджених у наведених "
            "роботах. Це обґрунтовує вибір структури моделі Page, "
            "але не автоматичне перенесення її числових коефіцієнтів."
        )

        st.markdown("#### Статус параметрів моделі")

        parameter_status = pd.DataFrame(
            {
                "Параметр": [
                    "X₀",
                    "Xₑ",
                    "k",
                    "n",
                ],
                "Статус": [
                    (
                        "Визначається з початкової вологості продукту "
                        "у пунктах 3–4"
                    ),
                    (
                        "Буде визначено на наступному етапі "
                        "як функцію температури та відносної вологості"
                    ),
                    (
                        "Визначається за узагальненою залежністю "
                        "Ramaj et al.: k=f(T, RH, v)"
                    ),
                    (
                        "Для узагальненої моделі прийнято n=0,784 "
                        "за Ramaj et al. (2021)"
                    ),
                ],
            }
        )

        st.dataframe(
            parameter_status,
            use_container_width=True,
            hide_index=True,
        )

        # Зберігаємо вибрану структуру моделі для наступних етапів.
        kinetic_model_definition = {
            "model_name": "Page",
            "model_equation": "MR = exp(-k * t**n)",
            "moisture_ratio_equation": (
                "MR = (X - Xe) / (X0 - Xe)"
            ),
            "k_equation": (
                "k = 2.8e-3 * exp(0.059*T) * "
                "RH**(-0.139) * v**0.025"
            ),
            "n": 0.784,
            "equilibrium_moisture_Xe": (
                "Modified Oswin, calculated in stage 13"
            ),
            "parameter_status": (
                "Generalized Page model from Ramaj et al. (2021)."
            ),
        }

        st.session_state["kinetic_model_definition"] = (
            kinetic_model_definition
        )

        st.markdown("#### Умови застосування моделі Page")

        st.write(
            "Фактична крива сушіння формується після визначення "
            "рівноважного вологовмісту "
            r"$X_{\mathrm{e}}$ та параметризації "
            r"$k$ і $n$ для відповідних умов сушіння."
        )

        st.warning(
            "Експериментально валідованою для Page є область "
            "T=10–50 °C, RH=20–60 %, v=0,15–1,00 м/с, "
            "початковий вологовміст зерна 0,282±0,015 кг/кг (≈22 % w.b.). "
            "У програмі значення k при виході RH за 20–60 % "
            "може бути обчислено як екстраполяція, але такі "
            "інтервали маркуються окремо і не вважаються "
            "експериментально валідованими."
        )

# ---------------------------------------------------------------------
# 8. РІВНОВАЖНА ВОЛОГІСТЬ ПШЕНИЦІ
# ---------------------------------------------------------------------
with tab_equilibrium:
    st.subheader(
        "Етап 13. Визначення рівноважної вологості продукту"
    )

    if MAT['key'] == 'apple':
        st.info('Для яблук рівноважну вологість узято з ізотерм десорбції Toujani et al. (2012), сорт Golden Delicious, 40–70 °C, активність води 0,05–0,89.')
        st.markdown('#### Модель Modified Oswin')
        st.markdown('**Формула 13.1я — рівноважний вологовміст яблук**')
        st.latex(r'X_{\mathrm{eq}}=\left(C_1+C_2T\right)\left(\frac{\varphi/100}{1-\varphi/100}\right)^{1/C_3},\qquad C_1=0{,}1928,\quad C_2=-1{,}920\cdot10^{-3}\;^\circ\mathrm{C}^{-1},\quad C_3=1{,}397')
        st.caption('Коефіцієнти — власна регресія за кривими Peleg із табл. 4 цієї статті: R² = 0,980, RMSE = 0,013 кг/кг. Для φ < 20 % формула занижує Xeq на 0,01–0,03 кг/кг. '
                   'Нижче 40 °C значення є екстраполяцією. T — температура повітря, °C; φ — відносна вологість, %.')
    else:
        st.info(
            "Для узгодженості з вибраною моделлю Page використовується "
            "та сама експериментальна робота Ramaj et al. (2021). "
            "Автори визначили рівноважний вологовміст пшениці сорту "
            "Pionier експериментально та апроксимували його моделлю "
            "Modified Oswin."
        )

        st.markdown("#### Модель Modified Oswin")

        st.markdown("**Формула 13.1 — рівноважний вологовміст пшениці**")

        st.latex(
            r"X_{\mathrm{eq}}="
            r"\left(C_1+C_2T\right)"
            r"\left("
            r"\frac{\varphi/100}{1-\varphi/100}"
            r"\right)^{1/C_3}"
        )

        st.markdown(
            r"""
де:

- \(X_{\mathrm{eq}}\) — рівноважний вологовміст пшениці на сухій основі, кг води/кг сухої речовини;
- \(T\) — температура сушильного агента, °C;
- \(\varphi\) — відносна вологість сушильного агента, %;
- \(C_1=0{,}129\);
- \(C_2=-6{,}460\cdot10^{-4}\;^\circ\mathrm{C}^{-1}\);
- \(C_3=2{,}944\).
        """
        )

        st.caption(
            "Діапазон експериментальної валідації Ramaj et al. (2021): "
            "10–50 °C та 5,7–86,8 % RH. За межами цього діапазону "
            "програма не виконує екстраполяцію."
        )

    if "psychro_model" not in st.session_state:
        st.warning(
            "Спочатку виконайте етап 9 у вкладці "
            "«Стан вологого повітря», щоб сформувати часовий ряд "
            "вологовмісту та атмосферного тиску."
        )
    else:
        psychro_for_eq = st.session_state["psychro_model"]

        drying_temp_for_eq = float(
            product["target_drying_temp_c"]
        )

        try:
            eq_profile, eq_summary = (
                calculate_equilibrium_moisture_profile(
                    psychro_df=psychro_for_eq,
                    drying_temperature_c=drying_temp_for_eq,
                )
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state[
                "equilibrium_moisture_profile"
            ] = eq_profile

            st.markdown(
                "#### Стан сушильного агента перед контактом із продуктом"
            )

            st.write(
                "У денному режимі повітря приводиться до заданої "
                f"температури сушіння **{drying_temp_for_eq:.1f} °C**. "
                "При чутливому нагріванні без додавання вологи "
                "вологовміст повітря не змінюється:"
            )

            st.markdown("**Формула 13.2 — незмінність вологовмісту при чуттєвому нагріванні**")

            st.latex(
                r"d_{\mathrm{після\ нагр}}="
                r"d_{\mathrm{зовн}}"
            )

            st.write(
                "Тому відносна вологість після нагрівання "
                "визначається заново за незмінного вологовмісту "
                "та поточного атмосферного тиску."
            )

            e1, e2, e3, e4 = st.columns(4)

            e1.metric(
                "Середня RH після нагрівання",
                (
                    f"{eq_summary['mean_drying_air_rh_pct']:.1f} %"
                    if pd.notna(
                        eq_summary["mean_drying_air_rh_pct"]
                    )
                    else "—"
                ),
            )

            e2.metric(
                "Середній Xeq",
                (
                    f"{eq_summary['mean_xeq_db_kg_kg']:.4f} кг/кг с.р."
                    if pd.notna(
                        eq_summary["mean_xeq_db_kg_kg"]
                    )
                    else "—"
                ),
            )

            e3.metric(
                "Середня рівноважна вологість",
                (
                    f"{eq_summary['mean_weq_wb_pct']:.2f} % w.b."
                    if pd.notna(
                        eq_summary["mean_weq_wb_pct"]
                    )
                    else "—"
                ),
            )

            e4.metric(
                "Інтервали поза областю моделі",
                str(eq_summary["invalid_active_intervals"]),
            )

            if eq_summary["invalid_active_intervals"] > 0:
                st.warning(
                    "Для частини активних інтервалів температура "
                    "або RH сушильного агента лежить поза "
                    "експериментальним діапазоном Modified Oswin. "
                    "Для цих інтервалів Xeq залишено порожнім, "
                    "щоб не виконувати необґрунтовану екстраполяцію."
                )
            else:
                st.success(
                    "Усі активні денні інтервали лежать у межах "
                    "експериментальної області Modified Oswin."
                )

            st.markdown("#### Часовий ряд")

            eq_columns = [
                "operating_mode",
                "T2M",
                "RH2M",
                "humidity_ratio_g_kg",
                "PS",
                "drying_air_temperature_c",
                "drying_air_inlet_rh_pct",
                "equilibrium_moisture_db_kg_kg",
                "equilibrium_moisture_wb_pct",
                "oswin_validity_ok",
            ]

            existing_eq_columns = [
                col
                for col in eq_columns
                if col in eq_profile.columns
            ]

            eq_display = eq_profile[existing_eq_columns].copy().rename(
                columns={
                    "operating_mode": "Режим",
                    "T2M": "Tзовн, °C",
                    "RH2M": "RHзовн, %",
                    "humidity_ratio_g_kg": "dзовн, г/кг с.п.",
                    "PS": "p, кПа",
                    "drying_air_temperature_c": "Tсуш, °C",
                    "drying_air_inlet_rh_pct": "RHсуш, %",
                    "equilibrium_moisture_db_kg_kg": "Xeq, кг/кг с.р.",
                    "equilibrium_moisture_wb_pct": "Weq, % в.б.",
                    "oswin_validity_ok": "У межах Modified Oswin",
                }
            )
            st.dataframe(
                eq_display,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown(
                "#### Рівноважний вологовміст на сухій основі"
            )

            st.line_chart(
                eq_profile[
                    ["equilibrium_moisture_db_kg_kg"]
                ].rename(
                    columns={
                        "equilibrium_moisture_db_kg_kg":
                        "Рівноважний вологовміст Xeq, кг/кг с.р."
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### Рівноважна вологість на вологій основі"
            )

            st.line_chart(
                eq_profile[
                    ["equilibrium_moisture_wb_pct"]
                ].rename(
                    columns={
                        "equilibrium_moisture_wb_pct":
                        "Рівноважна вологість Weq, % в.б."
                    }
                ),
                use_container_width=True,
            )

            st.warning(
                "Xeq не є фактичною вологістю продукту. Це рівноважне "
                "значення, до якого продукт прагне за тривалого контакту "
                "з повітрям за відповідних T і RH. Фактична зміна "
                "вологовмісту визначатиметься кінетичною моделлю."
            )

            st.download_button(
                "Завантажити профіль рівноважної вологості",
                data=dataframe_to_csv_bytes(eq_profile),
                file_name="equilibrium_moisture_profile.csv",
                mime="text/csv",
                use_container_width=True,
                key="download_equilibrium_moisture",
            )

# ---------------------------------------------------------------------
# 9. СИСТЕМА РІВНЯНЬ ТЕПЛО- І МАСООБМІНУ
# ---------------------------------------------------------------------
with tab_heat_mass:
    st.subheader(
        "Етап 14. Система рівнянь тепло- і масообміну "
        "в сушильній камері"
    )

    st.caption(
        "Етап 14 формує систему рівнянь тепло- і масообміну. Числовий розв'язок "
        "виконується в наступних розрахункових етапах після визначення параметрів "
        "потоку, рівноважної вологості та теплофізичних властивостей."
    )

    st.markdown("#### Система рівнянь")

    st.write(
        "За основу для подальшої моделі приймається одновимірний "
        "нестаціонарний опис спільного перенесення теплоти та "
        "вологи в шарі продукту. Для уникнення плутанини "
        "вологовміст повітря позначено d, а вологовміст продукту — X."
    )

    st.markdown("**Формула 14.1 — баланс енергії сушильного агента**")

    st.latex(
        r"\frac{\partial T_a}{\partial t}"
        r"=-\frac{v_a}{\varepsilon}"
        r"\frac{\partial T_a}{\partial x}"
        r"+"
        r"\frac{h_{a-p}a_s(T_p-T_a)}"
        r"{\varepsilon\rho_a(c_{a,d}+c_v d)}"
    )

    st.markdown("**Формула 14.2 — баланс енергії продукту**")

    st.latex(
        r"\frac{\partial T_p}{\partial t}"
        r"=\frac{1}"
        r"{\rho_{p,d}(c_{p,d}+c_wX)}"
        r"\left["
        r"h_{a-p}a_s(T_a-T_p)"
        r"-\rho_a v_a"
        r"\frac{\partial d}{\partial x}"
        r"\left("
        r"L_v+c_v(T_a-T_p)"
        r"\right)"
        r"\right]"
    )

    st.markdown("**Формула 14.3 — баланс вологи сушильного агента**")

    st.latex(
        r"\frac{\partial d}{\partial t}"
        r"=-\frac{v_a}{\varepsilon}"
        r"\frac{\partial d}{\partial x}"
        r"-\frac{\rho_{p,d}}"
        r"{\varepsilon\rho_a}"
        r"\frac{\partial X}{\partial t}"
    )

    st.markdown("**Формула 14.4 — зміна вологовмісту продукту за кінетичною моделлю**")

    if MAT['key'] == 'apple':
        st.latex(r"\frac{\partial X}{\partial t}=\left(X_0-X_{\mathrm{eq}}\right)\left[-nk\,t_{\mathrm{eff}}^{\,n-1}e^{-k\,t_{\mathrm{eff}}^{\,n}}+b\right]")
        st.caption('Для яблук — похідна моделі Midilli (формули 12.1я–12.5я). Для пшениці за моделлю Page вираз інший:')
    st.latex(
        r"\frac{\partial X}{\partial t}"
        r"=-nk\,t_{\mathrm{eff}}^{\,n-1}"
        r"\left(X-X_{\mathrm{eq}}\right)"
    )

    st.markdown("де:")

    st.markdown(
        r"""
- \(T_a\) — температура сушильного агента, °C;
- \(T_p\) — температура продукту, °C;
- \(d\) — вологовміст сушильного агента, кг води/кг сухого повітря;
- \(X\) — вологовміст продукту на сухій основі, кг води/кг сухої речовини;
- \(X_{\mathrm{eq}}\) — рівноважний вологовміст продукту;
- \(v_a\) — швидкість сушильного агента, м/с;
- \(\varepsilon\) — пористість шару;
- \(\rho_a\) — густина вологого повітря, кг/м³;
- \(\rho_{p,d}\) — об'ємна густина сухої речовини продукту, кг сухої речовини/м³ шару;
- \(h_{a-p}\) — коефіцієнт конвективного теплообміну між повітрям і продуктом, Вт/(м²·К);
- \(a_s\) — питома поверхня тепло- і масообміну продукту, м²/м³;
- \(c_{a,d}\) — питома теплоємність сухого повітря, Дж/(кг·К);
- \(c_v\) — питома теплоємність водяної пари, Дж/(кг·К);
- \(c_{p,d}\) — питома теплоємність сухої речовини продукту, Дж/(кг·К);
- \(c_w\) — питома теплоємність води, Дж/(кг·К);
- \(L_v\) — питома теплота випаровування води, Дж/кг;
- \(t_{\mathrm{eff}}\) — ефективний час сушіння, хв.
        """
    )

    if MAT['key'] == 'apple':
        st.markdown('#### Параметри Midilli для поточних умов')
        st.write('Характерний час τ і показник n визначаються на кожному інтервалі за формулами 12.4я–12.5я. Поза 40–80 °C, RH до 40 %, 0,5–2 м/с і 2–6 мм значення позначаються як екстраполяція.')
        st.markdown('**Формула 14.6я — межа зовнішнього масообміну**')
        st.latex(r'\dot m_{\mathrm{вип}}\le\frac{h_{\mathrm{ск}}}{c_{p,a}}A_{\mathrm{ск}}\left(d_{\mathrm{пов}}-d_a\right)')
        st.caption('hск — коефіцієнт тепловіддачі плоскої скибки, Вт/(м²·К); Aск — площа двох поверхонь скибок, м²; dпов — вологовміст повітря біля поверхні, кг/кг. '
                   'Діаметр скибки 60 мм — припущення. Обмеження діє на початку сушіння, коли поверхня мокра.')
    else:
        st.markdown("#### Параметри Page для поточних умов")

        st.write(
            "Для змінних умов коефіцієнт k визначається на кожному "
            "часовому інтервалі за Ramaj et al. (2021). Інтервали "
            "RH=20–60 % позначаються як валідовані; за межами цього "
            "діапазону k може бути обчислено як явна екстраполяція:"
        )

        st.markdown("**Формула 14.5 — коефіцієнт Page у системі тепло- і масообміну**")

        st.latex(
            r"k=2.8\cdot10^{-3}"
            r"\exp(0.059T_a)"
            r"RH^{-0.139}"
            r"v_a^{0.025},"
            r"\qquad n=0.784"
        )

    # Try to use a recommended velocity from Google Sheets only as a
    # starting value for the UI. If absent, use the same neutral
    # literature-domain example value used in the methodology example.
    default_velocity = 0.50

    try:
        if (
            "recommended_air_velocity_m_s" in product.index
            and pd.notna(product["recommended_air_velocity_m_s"])
        ):
            candidate_velocity = float(
                product["recommended_air_velocity_m_s"]
            )
            if 0.15 <= candidate_velocity <= 1.00:
                default_velocity = candidate_velocity
    except (TypeError, ValueError):
        pass

    air_velocity_stage14 = st.number_input(
        "Локальна швидкість через шар v_шар, м/с" if MAT['key'] == 'wheat' else 'Швидкість повітря через лоток, м/с',
        min_value=0.15,
        max_value=1.00,
        value=float(default_velocity),
        step=0.05,
        format="%.2f",
        key="stage14_air_velocity_m_s",
    )

    if MAT['key'] == 'apple':
        st.caption('Швидкість віднесено до повної площі лотка. Досліди проведено за 0,5–2 м/с; за меншої швидкості час є екстраполяцією.')
    else:
        st.caption(
            "Це локальна швидкість сушильного агента, яка входить "
            "у кореляцію Page. У Ramaj et al. повітря проходило через "
            "поровий об'єм зерна в циліндричному тримачі з перфорованим "
            "дном. Тому цю швидкість не слід автоматично множити на "
            "повний поперечний переріз сушильної камери."
        )

    if "equilibrium_moisture_profile" not in st.session_state:
        st.warning(
            "Спочатку сформуйте результати етапу 13 у вкладці "
            "«Рівноважна вологість»."
        )
    else:
        eq_stage14 = st.session_state[
            "equilibrium_moisture_profile"
        ]

        try:
            coupling_profile, coupling_summary = (
                prepare_heat_mass_transfer_inputs(
                    equilibrium_profile=eq_stage14,
                    air_velocity_m_s=float(air_velocity_stage14),
                )
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state[
                "heat_mass_transfer_input_profile"
            ] = coupling_profile

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Швидкість повітря",
                f"{coupling_summary['air_velocity_m_s']:.2f} м/с",
            )

            c2.metric(
                "Середнє k",
                (
                    f"{coupling_summary['mean_k_min_inv']:.5f} хв⁻¹"
                    if pd.notna(
                        coupling_summary["mean_k_min_inv"]
                    )
                    else "—"
                ),
            )

            c3.metric(
                "Валідовані інтервали",
                (
                    f"{coupling_summary['validated_active_intervals']}"
                    f"/{coupling_summary['active_intervals']}"
                ),
            )

            c4.metric(
                "Екстрапольовані за RH",
                (
                    f"{coupling_summary['extrapolated_active_intervals']}"
                    f"/{coupling_summary['active_intervals']}"
                ),
            )

            if coupling_summary[
                "extrapolated_active_intervals"
            ] > 0:
                if MAT['key'] == 'apple':
                    st.warning('Частина денних інтервалів лежить поза умовами дослідів (40–80 °C, RH до 40 %, 0,5–2 м/с, 2–6 мм). Їх позначено як екстраполяцію.')
                else:
                    st.warning(
                        "Для частини денних інтервалів RH лежить поза "
                        "експериментальним діапазоном Page 20–60 %. "
                        "Коефіцієнт k для них розраховується за тією самою "
                        "кореляцією, але статус інтервалу встановлюється "
                        "як «page_rh_extrapolation». Фактичне RH не "
                        "замінюється штучно на 20 або 60 %."
                    )

                s1, s2 = st.columns(2)

                s1.metric(
                    "Середня |Δk| від граничного RH",
                    (
                        f"{coupling_summary['mean_abs_k_extrapolation_difference_pct']:.2f} %"
                    ),
                )

                s2.metric(
                    "Максимальна |Δk| від граничного RH",
                    (
                        f"{coupling_summary['max_abs_k_extrapolation_difference_pct']:.2f} %"
                    ),
                )

                if MAT['key'] == 'apple':
                    st.caption('Δk — порівняння k за фактичним RH з k за RH, обмеженим 40 %.')
                else:
                    st.caption(
                        "Δk тут є лише діагностикою: порівнюється k за "
                        "фактичним RH з k, який був би отриманий при "
                        "обмеженні RH найближчою межею валідованого "
                        "діапазону (20 або 60 %). У сам розрахунок "
                        "використовується k за фактичним RH."
                    )

            if coupling_summary[
                "unusable_active_intervals"
            ] > 0:
                if MAT['key'] == 'apple':
                    st.error('Є денні інтервали, для яких модель яблук непридатна.')
                else:
                    st.error(
                        "Є денні інтервали, для яких повна зв'язка "
                        "Page + Modified Oswin непридатна: температура "
                        "або швидкість лежить поза областю Page, або "
                        "параметри лежать поза областю Modified Oswin."
                    )

            if (
                coupling_summary["extrapolated_active_intervals"] == 0
                and coupling_summary["unusable_active_intervals"] == 0
            ):
                if MAT['key'] == 'apple':
                    st.success('Усі активні денні інтервали лежать у межах дослідів Midilli.')
                else:
                    st.success(
                        "Усі активні денні інтервали лежать у межах "
                        "експериментальної області Page."
                    )

            stage14_columns = [
                "operating_mode",
                "drying_air_temperature_c",
                "drying_air_inlet_rh_pct",
                "air_velocity_m_s",
                "equilibrium_moisture_db_kg_kg",
                "page_k_min_inv",
                "page_n",
                "page_status",
                "drying_model_status",
                "page_validity_ok",
                "page_extrapolated_rh",
                "page_rh_clipped_for_check_pct",
                "page_k_rh_clipped_check_min_inv",
                "page_k_extrapolation_difference_pct",
            ]

            existing_stage14_columns = [
                col
                for col in stage14_columns
                if col in coupling_profile.columns
            ]

            st.markdown(
                "#### Часовий ряд уже визначених параметрів системи"
            )

            stage14_display = coupling_profile[existing_stage14_columns].copy().rename(
                columns={
                    "operating_mode": "Режим",
                    "drying_air_temperature_c": "Tₐ, °C",
                    "drying_air_inlet_rh_pct": "RHₐ, %",
                    "air_velocity_m_s": "vшар, м/с",
                    "equilibrium_moisture_db_kg_kg": "Xeq, кг/кг с.р.",
                    "page_k_min_inv": "k, хв⁻ⁿ",
                    "page_n": "n, –",
                    "page_status": "Статус Page",
                    "drying_model_status": "Статус моделі сушіння",
                    "page_validity_ok": "У межах Page",
                    "page_extrapolated_rh": "Екстраполяція за RH",
                    "page_rh_clipped_for_check_pct": "RH для контрольної оцінки, %",
                    "page_k_rh_clipped_check_min_inv": "k контрольне, хв⁻ⁿ",
                    "page_k_extrapolation_difference_pct": "Відхилення k, %",
                }
            )
            st.dataframe(
                stage14_display,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown(
                "#### Зміна коефіцієнта k в активному режимі"
            )

            st.line_chart(
                coupling_profile[
                    ["page_k_min_inv"]
                ].rename(
                    columns={
                        "page_k_min_inv":
                        "Коефіцієнт k, хв⁻ⁿ"
                    }
                ),
                use_container_width=True,
            )

            st.download_button(
                "Завантажити вхідні параметри тепло- і масообміну",
                data=dataframe_to_csv_bytes(
                    coupling_profile
                ),
                file_name=(
                    "heat_mass_transfer_input_profile.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_heat_mass_inputs",
            )

    st.markdown("#### Що ще потрібно для числового розв'язку")

    missing_parameters = pd.DataFrame(
        {
            "Параметр": [
                "ε",
                "ρp,d",
                "ha-p",
                "as",
                "cp,d",
                "Tp,0",
                "Витрата сушильного агента",
                "Стан повітря на виході",
            ],
            "Призначення": [
                "Пористість шару продукту",
                "Об'ємна густина сухої речовини в шарі",
                "Конвективний теплообмін повітря-продукт",
                "Питома поверхня продукту в шарі",
                "Теплоємність сухої речовини продукту",
                "Початкова температура продукту",
                "Зв'язок швидкості потоку з масовою витратою",
                "Результат спільного балансу повітря і продукту",
            ],
            "Статус": [
                "ще не задано",
                "ще не визначено",
                "ще не визначено",
                "ще не визначено",
                "ще не задано",
                "ще не задано",
                "визначатиметься на етапі 15",
                "визначатиметься на етапі 15",
            ],
        }
    )

    st.dataframe(
        missing_parameters,
        use_container_width=True,
        hide_index=True,
    )

    st.warning(
        "На етапі 14 формується система та обчислюються "
        "ті її коефіцієнти, які вже мають обґрунтовані вхідні дані. "
        "Повний розрахунок X(t), Tₚ(t), витрати повітря і стану "
        "повітря на виході переноситься на етап 15."
    )

# ---------------------------------------------------------------------
# 10. СПІЛЬНИЙ РОЗРАХУНОК СУШІННЯ
# ---------------------------------------------------------------------
with tab_coupled:
    st.subheader(
        "Етап 15. Зональний спільний розрахунок сушіння"
    )

    if MAT['key'] == 'apple':
        st.info('Повітря послідовно проходить крізь лотки зі скибками. На кожному лотку враховано його температуру, RH, рівноважну вологість, кінетику Midilli та межу зовнішнього масообміну.')
        model_x0 = float(product['initial_moisture_pct']) / (100.0 - float(product['initial_moisture_pct']))
        st.markdown('#### 1. Обмеження вихідної моделі')
        st.write(f"У дослідах Golab початковий вологовміст 5,0–6,4 кг/кг с.р. Наша модель: **X₀ = {model_x0:.2f} кг/кг с.р.** ({float(product['initial_moisture_pct']):.1f} % w.b.).")
        (st.success if 5.0 <= model_x0 <= 6.4 else st.warning)('Початкова вологість у межах дослідів.' if 5.0 <= model_x0 <= 6.4 else 'Початкова вологість поза межами дослідів.')
    else:
        st.info(
            "На цьому етапі локальна швидкість v_шар відділена від "
            "загальної продуктивності вентилятора. У Ramaj et al. "
            "швидкість вимірювалася для повітря, що проходило через "
            "поровий об'єм зерна у тримачі з перфорованим дном. "
            "Тому V̇вент визначається через активну площу проходу "
            "безпосередньо через продукт, а не через повний переріз камери."
        )

        st.markdown("#### 1. Обмеження вихідної Page-моделі")

        source_x0 = 0.282
        source_x0_unc = 0.015
        source_w0 = source_x0 / (1.0 + source_x0) * 100.0

        model_x0 = (
            float(product["initial_moisture_pct"]) / 100.0
        ) / (
            1.0
            - float(product["initial_moisture_pct"]) / 100.0
        )

        st.write(
            "Ramaj et al. (2021), зерно перед сушінням зволожено до "
            f"**X₀={source_x0:.3f}±{source_x0_unc:.3f} кг/кг d.b.** "
            f"(≈ **{source_w0:.2f} % w.b.**). "
            "Наша модель: "
            f"**X₀={model_x0:.3f} кг/кг d.b.** "
            f"({float(product['initial_moisture_pct']):.1f} % w.b.)."
        )

        if model_x0 > source_x0 + source_x0_unc:
            st.warning(
                "Початкова частина процесу є екстраполяцією Page "
                "за станом продукту. Вона маркується окремо; "
                "штучний коригувальний коефіцієнт не вводиться."
            )
        else:
            st.success(
                "Початкова вологість зерна лежить у межах дослідів, "
                "за якими визначено коефіцієнти Page."
            )

    if "heat_mass_transfer_input_profile" not in st.session_state:
        st.warning(
            "Спочатку виконайте етап 14 у вкладці "
            "«Тепло- і масообмін»."
        )
    elif "dryer_geometry" not in st.session_state:
        st.warning(
            "Спочатку задайте геометрію сушильної камери."
        )
    else:
        stage15_input = st.session_state[
            "heat_mass_transfer_input_profile"
        ]

        geometry15 = st.session_state[
            "dryer_geometry"
        ]

        tray_area = float(
            geometry15["tray_area_m2"]
        )
        tray_count_geom = int(
            geometry15.get("tray_count", 1)
        )
        total_drying_area = float(
            geometry15["total_drying_area_m2"]
        )
        chamber_cross_section = float(
            geometry15["gross_flow_area_m2"]
        )

        st.markdown(
            "#### 2. Схема повітророзподілу через продукт"
        )

        airflow_scheme = st.radio(
            "Оберіть фізичну схему проходження повітря",
            options=[
                "Послідовний тракт через лотки",
                "Паралельний розподіл між лотками",
                "Користувацька кількість паралельних трактів",
            ],
            index=0,
            key="stage15_airflow_scheme",
        )

        if airflow_scheme == "Послідовний тракт через лотки":
            parallel_path_count = 1
            st.write(
                "Одне й те саме повітря послідовно проходить "
                "через зони/шари продукту. Для зв'язку з v_шар "
                "використовується площа одного активного шару."
            )

        elif airflow_scheme == "Паралельний розподіл між лотками":
            parallel_path_count = tray_count_geom
            st.write(
                "Загальний потік вентилятора ділиться між "
                f"**{tray_count_geom}** однаковими паралельними "
                "трактами. Кожен тракт має ту саму локальну "
                "швидкість v_шар."
            )

        else:
            parallel_path_count = int(
                st.number_input(
                    "Кількість однакових паралельних трактів",
                    min_value=1,
                    max_value=50,
                    value=max(1, tray_count_geom),
                    step=1,
                    key="stage15_parallel_path_count",
                )
            )

        st.markdown(
            "#### 3. Активна площа одного повітряного тракту"
        )

        st.write(
            f"Корисна площа одного лотка за геометрією: "
            f"**{tray_area:.4f} м²**. "
            f"Сумарна площа сушіння: **{total_drying_area:.4f} м²**. "
            f"Повний переріз камери: **{chamber_cross_section:.4f} м²**."
        )

        area_basis = st.radio(
            "Як задати площу, перпендикулярну локальному потоку через продукт?",
            options=[
                "Площа одного лотка",
                "Задати вручну",
            ],
            index=0,
            key="stage15_area_basis",
        )

        if area_basis == "Площа одного лотка":
            active_area_per_path = tray_area
        else:
            active_area_per_path = st.number_input(
                "Активна площа одного тракту Aшар, м²",
                min_value=0.001,
                value=float(tray_area),
                step=0.01,
                format="%.4f",
                key="stage15_active_area_per_path_m2",
            )

        st.caption(
            "Це площа поперечного перерізу шару, до якої відноситься "
            "локальна superficial velocity v_шар. Вона не є сумою "
            "площ отворів перфорації. Для packed/thin-layer потоку "
            "superficial velocity відноситься до повної площі "
            "поперечного перерізу шару."
        )

        st.markdown(
            "#### 4. Зв'язок v_шар із продуктивністю вентилятора"
        )

        page_velocity_series = pd.to_numeric(
            stage15_input["air_velocity_m_s"],
            errors="coerce",
        )

        v_page_design = float(
            page_velocity_series.dropna().iloc[0]
            if not page_velocity_series.dropna().empty
            else 0.50
        )

        flow_one_path_m3_h = (
            v_page_design
            * float(active_area_per_path)
            * 3600.0
        )

        flow_total_m3_h = (
            flow_one_path_m3_h
            * int(parallel_path_count)
        )

        old_wrong_mapping_m3_h = (
            v_page_design
            * chamber_cross_section
            * 3600.0
        )

        st.markdown("**Формула 15.1 — об’ємна витрата повітря через один тракт**")

        st.latex(
            r"\dot V_{\mathrm{тракт}}"
            r"=v_{\mathrm{шар}}A_{\mathrm{шар}}"
        )

        st.markdown("**Формула 15.2 — сумарна витрата вентилятора**")

        st.latex(
            r"\dot V_{\mathrm{вент}}"
            r"=N_{\parallel}\dot V_{\mathrm{тракт}}"
        )

        st.caption(
            "Позначення: V̇тракт — витрата повітря через один тракт, м³/с; vшар — локальна швидкість у шарі, м/с; "
            "Aшар — активна площа потоку, м²; N∥ — кількість паралельних трактів; V̇вент — сумарна витрата вентилятора, м³/с."
        )

        f1, f2, f3, f4 = st.columns(4)

        f1.metric(
            "v_шар",
            f"{v_page_design:.2f} м/с",
        )

        f2.metric(
            "A шару одного тракту",
            f"{float(active_area_per_path):.3f} м²",
        )

        f3.metric(
            "Витрата одного тракту",
            f"{flow_one_path_m3_h:.0f} м³/год",
        )

        f4.metric(
            "Загальна витрата вентилятора",
            f"{flow_total_m3_h:.0f} м³/год",
        )

        st.write(
            "Для порівняння, стара схема автоматично множила "
            f"v_шар на повний переріз камери і давала "
            f"**{old_wrong_mapping_m3_h:.0f} м³/год**. "
            "Це значення більше не використовується у розрахунку."
        )

        if (
            airflow_scheme
            == "Паралельний розподіл між лотками"
        ):
            st.info(
                "У паралельній схемі зональна модель розраховує "
                "один репрезентативний тракт із 1/N частиною "
                "продукту, а потім масштабує видалену воду та "
                "витрату повітря на всі однакові тракти."
            )

        st.markdown(
            "#### 5. Дискретизація репрезентативного тракту"
        )

        zone_count_stage15 = st.number_input(
            "Кількість розрахункових зон уздовж одного тракту",
            min_value=2,
            max_value=20,
            value=5,
            step=1,
            key="zone_count_stage15",
        )

        st.caption(
            "Це чисельна дискретизація вздовж потоку, а не "
            "кількість лотків."
        )

        current_balance15 = calculate_mass_balance(
            float(initial_mass_kg),
            float(product["initial_moisture_pct"]),
            float(product["final_moisture_pct"]),
        )

        try:
            (
                coupled_profile,
                coupled_zone_profile,
                coupled_summary,
            ) = simulate_zonal_coupled_drying_stage15(
                input_profile=stage15_input,
                dry_matter_kg=float(
                    current_balance15["dry_matter_kg"]
                ),
                initial_x_db=float(
                    current_balance15["initial_dry_basis"]
                ),
                target_x_db=float(
                    current_balance15["final_dry_basis"]
                ),
                step_minutes=int(model_step_minutes),
                active_flow_area_per_path_m2=float(
                    active_area_per_path
                ),
                parallel_path_count=int(
                    parallel_path_count
                ),
                zone_count=int(zone_count_stage15),
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state[
                "coupled_drying_profile"
            ] = coupled_profile

            st.session_state[
                "coupled_drying_zone_profile"
            ] = coupled_zone_profile

            st.session_state[
                "coupled_drying_summary"
            ] = coupled_summary

            r1, r2, r3, r4 = st.columns(4)

            r1.metric(
                "Кінцева середня вологість",
                (
                    f"{coupled_summary['final_average_wb_pct']:.2f} "
                    "% w.b."
                ),
            )

            r2.metric(
                "Видалено води",
                (
                    f"{coupled_summary['total_water_removed_kg']:.3f} "
                    "кг"
                ),
            )

            r3.metric(
                "Середня фактична швидкість",
                (
                    f"{coupled_summary['mean_actual_removal_rate_kg_h']:.4f} "
                    "кг/год"
                ),
            )

            r4.metric(
                "Середня активна V̇вент",
                (
                    f"{coupled_summary['mean_fan_flow_total_m3_h']:.0f} "
                    "м³/год"
                ),
            )

            p1, p2, p3 = st.columns(3)

            p1.metric(
                "Паралельних трактів",
                str(coupled_summary["parallel_path_count"]),
            )

            p2.metric(
                "Витрата одного тракту",
                (
                    f"{coupled_summary['mean_fan_flow_per_path_m3_h']:.0f} "
                    "м³/год"
                ),
            )

            p3.metric(
                "Сумарна активна площа",
                (
                    f"{coupled_summary['active_flow_area_total_m2']:.3f} "
                    "м²"
                ),
            )

            if coupled_summary["target_reached"]:
                st.success(
                    "Усі розрахункові зони досягли заданої "
                    "кінцевої вологості. Після цього активний "
                    "потік сушіння автоматично вимикається."
                )

                if coupled_summary["target_time"]:
                    st.write(
                        "Момент досягнення цілі: "
                        f"**{coupled_summary['target_time']}**."
                    )
            else:
                st.warning(
                    "За заданої тривалості не всі зони досягли "
                    "кінцевої вологості."
                )

            st.markdown(
                "#### 6. Контроль екстраполяції за X₀"
            )

            e1, e2 = st.columns(2)

            e1.metric(
                "Вода в зоні екстраполяції X₀",
                (
                    f"{coupled_summary['source_extrapolated_removed_kg']:.3f} "
                    "кг"
                ),
            )

            e2.metric(
                "Частка від усієї видаленої води",
                (
                    f"{coupled_summary['source_extrapolated_removed_fraction_pct']:.1f} "
                    "%"
                ),
            )

            st.markdown(
                "#### 7. Обмеження здатністю повітря переносити вологу"
            )

            a1, a2 = st.columns(2)

            a1.metric(
                "Інтервали з обмеженням повітрям",
                str(
                    coupled_summary[
                        "air_capacity_limited_intervals"
                    ]
                ),
            )

            a2.metric(
                "Зменшення видалення води",
                (
                    f"{coupled_summary['air_capacity_limited_water_difference_kg']:.3f} "
                    "кг"
                ),
            )

            if (
                coupled_summary[
                    "page_rh_extrapolated_intervals"
                ] > 0
            ):
                if MAT['key'] == 'apple':
                    st.warning('Є інтервали поза умовами дослідів Midilli. Вони маркуються окремо.')
                else:
                    st.warning(
                        "Є інтервали з екстраполяцією Page за RH "
                        "поза 20–60 %. Вони маркуються окремо."
                    )

            if coupled_summary["unusable_intervals"] > 0:
                if MAT['key'] == 'apple':
                    st.error('Є інтервали, де хоча б одна зона виходить за межі моделі яблук.')
                else:
                    st.error(
                        "Є інтервали, де хоча б одна зона виходить "
                        "за допустимі T/v Page або область Modified Oswin."
                    )

            st.markdown(
                "#### 8. Порівняння фактичної та цільової вологості"
            )

            comparison_df = pd.DataFrame(
                index=coupled_profile.index
            )

            comparison_df[
                "Зональна модель, % w.b."
            ] = coupled_profile[
                "zonal_average_moisture_end_wb_pct"
            ]

            if (
                "required_moisture_removal_profile"
                in st.session_state
            ):
                target_profile15 = st.session_state[
                    "required_moisture_removal_profile"
                ]

                if len(target_profile15) == len(comparison_df):
                    comparison_df[
                        "Цільова траєкторія, % w.b."
                    ] = target_profile15[
                        "target_product_moisture_wb_pct"
                    ].to_numpy()

            st.line_chart(
                comparison_df,
                use_container_width=True,
            )

            st.markdown(
                "#### 9. Фактична швидкість видалення води"
            )

            st.line_chart(
                coupled_profile[
                    ["actual_water_removal_rate_kg_h"]
                ].rename(
                    columns={
                        "actual_water_removal_rate_kg_h":
                        "Фактична швидкість видалення води ṁв,факт, кг/год"
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### 10. Загальна продуктивність вентилятора"
            )

            st.line_chart(
                coupled_profile[
                    ["fan_volume_flow_total_m3_h"]
                ].rename(
                    columns={
                        "fan_volume_flow_total_m3_h":
                        "Об’ємна витрата вентилятора V̇вент, м³/год"
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### 11. Зміна стану повітря вздовж тракту"
            )

            air_chart = pd.DataFrame(
                index=coupled_profile.index
            )

            air_chart["d вхід, г/кг"] = (
                coupled_profile[
                    "zonal_air_inlet_humidity_ratio_kg_kg"
                ] * 1000.0
            )

            air_chart["d вихід, г/кг"] = (
                coupled_profile[
                    "zonal_air_outlet_humidity_ratio_g_kg"
                ]
            )

            st.line_chart(
                air_chart,
                use_container_width=True,
            )

            st.markdown(
                "#### 12. Деталізація по зонах"
            )

            if not coupled_zone_profile.empty:
                zone_cols15 = [
                    "time_local", "zone", "page_velocity_m_s", "x_start_db_kg_kg", "x_end_db_kg_kg",
                    "moisture_end_wb_pct", "air_inlet_temp_c", "air_inlet_rh_pct",
                    "air_inlet_humidity_ratio_g_kg", "xeq_db_kg_kg", "page_k_min_inv",
                    "actual_water_removed_total_kg", "air_outlet_temp_c", "air_outlet_rh_pct",
                    "air_outlet_humidity_ratio_g_kg", "air_capacity_limited",
                ]
                zone_cols15 = [c for c in zone_cols15 if c in coupled_zone_profile.columns]
                zone_display15 = coupled_zone_profile[zone_cols15].copy().rename(
                    columns={
                        "time_local": "Час", "zone": "Зона", "page_velocity_m_s": "vшар, м/с",
                        "x_start_db_kg_kg": "Xпоч, кг/кг с.р.", "x_end_db_kg_kg": "Xкін, кг/кг с.р.",
                        "moisture_end_wb_pct": "Wкін, % в.б.", "air_inlet_temp_c": "Tпов,вх, °C",
                        "air_inlet_rh_pct": "RHпов,вх, %", "air_inlet_humidity_ratio_g_kg": "dпов,вх, г/кг с.п.",
                        "xeq_db_kg_kg": "Xeq, кг/кг с.р.", "page_k_min_inv": "k, хв⁻ⁿ",
                        "actual_water_removed_total_kg": "Δmв, кг", "air_outlet_temp_c": "Tпов,вих, °C",
                        "air_outlet_rh_pct": "RHпов,вих, %", "air_outlet_humidity_ratio_g_kg": "dпов,вих, г/кг с.п.",
                        "air_capacity_limited": "Обмеження вологоємністю повітря",
                    }
                )
                st.dataframe(
                    zone_display15,
                    use_container_width=True,
                    hide_index=True,
                )

            st.download_button(
                "Завантажити часовий ряд зональної моделі",
                data=dataframe_to_csv_bytes(
                    coupled_profile
                ),
                file_name=(
                    "zonal_coupled_drying_airflow_linked.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_zonal_coupled_stage15_v12",
            )

            if not coupled_zone_profile.empty:
                st.download_button(
                    "Завантажити деталізацію по зонах",
                    data=dataframe_to_csv_bytes(
                        coupled_zone_profile
                    ),
                    file_name=(
                        "zonal_coupled_drying_airflow_linked_details.csv"
                    ),
                    mime="text/csv",
                    use_container_width=True,
                    key="download_zonal_details_stage15_v12",
                )

            if MAT['key'] == 'apple':
                st.warning('Схема повітророзподілу є конструктивним вибором. За обдуву вздовж лотків швидкість біля скибок буде іншою; це треба перевірити дослідом.')
            else:
                st.warning(
                    "Схема повітророзподілу є конструктивним вибором. "
                    "Якщо реальна сушарка має горизонтальний обдув над "
                    "лотками, а не проходження повітря крізь шар зерна, "
                    "пряме перенесення v_шар із Ramaj потребуватиме "
                    "окремого обґрунтування або експериментальної "
                    "валідації."
                )

# ---------------------------------------------------------------------
# 11. ПЕРЕВІРКА ПРОДУКТИВНОСТІ СУШІННЯ
# ---------------------------------------------------------------------
with tab_performance:
    st.subheader(
        "Етап 16. Перевірка забезпечення потрібної "
        "швидкості видалення води"
    )

    st.info(
        "На цьому етапі цільова траєкторія з пункту 10 "
        "порівнюється з фактичною зональною кінетикою з пункту 15. "
        "Основним критерієм є не миттєва швидкість після дострокового "
        "завершення сушіння, а накопичувальне виконання заданого "
        "графіка видалення води."
    )

    st.markdown("#### Основні критерії")

    st.markdown("**Формула 16.1 — відхилення миттєвої швидкості видалення води**")

    st.latex(
        r"\Delta\dot m_{\mathrm{в}}(t)"
        r"=\dot m_{\mathrm{в,факт}}(t)"
        r"-\dot m_{\mathrm{в,потр}}(t)"
    )

    st.markdown("**Формула 16.2 — відхилення накопиченої маси видаленої води**")

    st.latex(
        r"\Delta m_{\Sigma}(t)"
        r"=m_{\mathrm{в,факт},\Sigma}(t)"
        r"-m_{\mathrm{в,ціль},\Sigma}(t)"
    )

    st.markdown("**Формула 16.3 — коефіцієнт продуктивності сушіння**")

    st.latex(
        r"K_{\mathrm{прод}}"
        r"=\frac{\overline{\dot m}_{\mathrm{в,факт}}}"
        r"{\overline{\dot m}_{\mathrm{в,потр}}}"
    )

    st.markdown("**Формула 16.4 — резерв або дефіцит активного часу**")

    st.latex(
        r"\Delta\tau"
        r"=\tau_{\mathrm{актив,потр}}"
        r"-\tau_{\mathrm{актив,факт}}"
    )

    st.caption(
        "Позначення: ṁв,факт і ṁв,потр — фактична та потрібна швидкості видалення води; "
        "mв,Σ — накопичена маса видаленої води; Kпрод — коефіцієнт продуктивності; Δτ — різниця активного часу."
    )

    st.write(
        "Якщо ΔmΣ(t)<0 до моменту досягнення кінцевої вологості, "
        "сушарка відстає від цільового графіка. Якщо кінцева "
        "вологість досягнута раніше, нульова швидкість після цього "
        "не вважається дефіцитом продуктивності."
    )

    if "coupled_drying_profile" not in st.session_state:
        st.warning(
            "Спочатку виконайте етап 15 у вкладці "
            "«Спільний розрахунок сушіння»."
        )

    elif (
        "required_moisture_removal_profile"
        not in st.session_state
    ):
        st.warning(
            "Спочатку сформуйте цільовий профіль у пункті 10."
        )

    else:
        actual16 = st.session_state[
            "coupled_drying_profile"
        ]

        target16 = st.session_state[
            "required_moisture_removal_profile"
        ]

        balance16 = calculate_mass_balance(
            float(initial_mass_kg),
            float(product["initial_moisture_pct"]),
            float(product["final_moisture_pct"]),
        )

        try:
            performance_profile, performance_summary = (
                evaluate_drying_performance_stage16(
                    coupled_profile=actual16,
                    target_profile=target16,
                    water_to_remove_kg=float(
                        balance16["water_to_remove_kg"]
                    ),
                    step_minutes=int(model_step_minutes),
                )
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state[
                "drying_performance_profile"
            ] = performance_profile

            st.session_state[
                "drying_performance_summary"
            ] = performance_summary

            p1, p2, p3, p4 = st.columns(4)

            p1.metric(
                "Потрібна середня швидкість",
                (
                    f"{performance_summary['required_average_rate_kg_h']:.4f} "
                    "кг/год"
                ),
            )

            p2.metric(
                "Фактична середня швидкість",
                (
                    f"{performance_summary['actual_average_rate_kg_h']:.4f} "
                    "кг/год"
                ),
            )

            p3.metric(
                "Коефіцієнт продуктивності",
                (
                    f"{performance_summary['productivity_factor']:.2f}"
                ),
            )

            p4.metric(
                "Розрахунковий запас продуктивності",
                (
                    f"{performance_summary['productivity_reserve_pct']:.1f} %"
                ),
            )

            t1, t2, t3, t4 = st.columns(4)

            t1.metric(
                "Потрібний активний час",
                (
                    f"{performance_summary['required_active_hours']:.2f} "
                    "год"
                ),
            )

            t2.metric(
                "Фактичний активний час",
                (
                    f"{performance_summary['actual_active_hours']:.2f} "
                    "год"
                ),
            )

            t3.metric(
                "Запас активного часу",
                (
                    f"{performance_summary['active_time_reserve_h']:.2f} "
                    "год"
                ),
            )

            t4.metric(
                "Інтервали відставання від графіка",
                str(
                    performance_summary[
                        "behind_schedule_intervals"
                    ]
                ),
            )

            if performance_summary[
                "completion_criterion_met"
            ]:
                if performance_summary[
                    "schedule_never_behind_until_completion"
                ]:
                    st.success(
                        "Поточна модель прогнозує, що сушарка "
                        "забезпечує потрібну продуктивність і не "
                        "відстає від накопичувального цільового "
                        "графіка до моменту досягнення кінцевої "
                        "вологості."
                    )
                else:
                    st.warning(
                        "Кінцеву вологість досягнуто, але на окремих "
                        "інтервалах накопичувальний фактичний профіль "
                        "відставав від цільового графіка."
                    )
            else:
                st.error(
                    "За заданої тривалості процесу модель не забезпечує "
                    "видалення всієї потрібної маси води."
                )

            if performance_summary["completion_time"]:
                st.write(
                    "Розрахунковий момент завершення сушіння "
                    "(кінець останнього розрахункового інтервалу): "
                    f"**{performance_summary['completion_time']}**."
                )

            st.markdown(
                "#### Порівняння миттєвої швидкості"
            )

            rate_chart = performance_profile[
                [
                    "required_rate_kg_h",
                    "actual_rate_kg_h",
                ]
            ].rename(
                columns={
                    "required_rate_kg_h": (
                        "Потрібна швидкість, кг/год"
                    ),
                    "actual_rate_kg_h": (
                        "Фактична швидкість, кг/год"
                    ),
                }
            )

            st.line_chart(
                rate_chart,
                use_container_width=True,
            )

            st.caption(
                "Після дострокового досягнення 13 % фактична "
                "швидкість стає нульовою. Це не означає дефіцит: "
                "технологічна ціль уже виконана."
            )

            st.markdown(
                "#### Накопичувальне видалення води"
            )

            cumulative_chart = performance_profile[
                [
                    "target_cumulative_removed_kg",
                    "actual_cumulative_removed_kg",
                ]
            ].rename(
                columns={
                    "target_cumulative_removed_kg": (
                        "Цільове накопичувальне видалення, кг"
                    ),
                    "actual_cumulative_removed_kg": (
                        "Фактичне накопичувальне видалення, кг"
                    ),
                }
            )

            st.line_chart(
                cumulative_chart,
                use_container_width=True,
            )

            st.markdown(
                "#### Запас / дефіцит відносно цільового графіка"
            )

            st.line_chart(
                performance_profile[
                    ["cumulative_margin_kg"]
                ].rename(
                    columns={
                        "cumulative_margin_kg": (
                            "ΔmΣ, кг"
                        )
                    }
                ),
                use_container_width=True,
            )

            st.write(
                "Мінімальний накопичувальний запас до завершення: "
                f"**{performance_summary['minimum_cumulative_margin_kg']:.4f} кг**."
            )

            st.write(
                "Максимальне випередження цільового графіка: "
                f"**{performance_summary['maximum_cumulative_lead_kg']:.4f} кг**."
            )

            # Methodological warning from stage 15.
            if "coupled_drying_summary" in st.session_state:
                stage15_summary = st.session_state[
                    "coupled_drying_summary"
                ]

                extrapolation_share = float(
                    stage15_summary.get(
                        "source_extrapolated_removed_fraction_pct",
                        0.0,
                    )
                )

                if extrapolation_share > 0:
                    st.warning(
                        "Запас продуктивності вище є прогнозом "
                        "поточної математичної моделі, а не вже "
                        "експериментально підтвердженим запасом. "
                        f"Приблизно {extrapolation_share:.1f} % "
                        "видаленої води в етапі 15 припадає на "
                        "область екстраполяції кінетичної моделі за початковим "
                        "вологовмістом продукту."
                    )

            performance_display = performance_profile[
                [
                    "operating_mode", "required_rate_kg_h", "actual_rate_kg_h", "rate_difference_kg_h",
                    "target_cumulative_removed_kg", "actual_cumulative_removed_kg", "cumulative_margin_kg",
                    "target_moisture_wb_pct", "actual_moisture_wb_pct", "schedule_status",
                ]
            ].copy().rename(
                columns={
                    "operating_mode": "Режим", "required_rate_kg_h": "ṁв,потр, кг/год",
                    "actual_rate_kg_h": "ṁв,факт, кг/год", "rate_difference_kg_h": "Δṁв, кг/год",
                    "target_cumulative_removed_kg": "mв,ціль,Σ, кг", "actual_cumulative_removed_kg": "mв,факт,Σ, кг",
                    "cumulative_margin_kg": "ΔmΣ, кг", "target_moisture_wb_pct": "Wціль, % в.б.",
                    "actual_moisture_wb_pct": "Wфакт, % в.б.", "schedule_status": "Статус графіка",
                }
            )
            st.dataframe(
                performance_display,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Завантажити перевірку продуктивності",
                data=dataframe_to_csv_bytes(
                    performance_profile
                ),
                file_name=(
                    "stage16_drying_performance_check.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_stage16_performance",
            )

# ---------------------------------------------------------------------
# 12. НАГРІВАННЯ СУШИЛЬНОГО АГЕНТА
# ---------------------------------------------------------------------
with tab_air_heating:
    st.subheader(
        "Етап 17. Розрахунок теплоти на нагрівання "
        "сушильного агента"
    )

    st.info(
        "На цьому етапі визначається лише теплова потужність, "
        "потрібна для нагрівання зовнішнього вологого повітря "
        "до заданої температури сушіння перед входом у камеру. "
        "Теплота випаровування, нагрівання продукту, конструкцій, "
        "теплові втрати та рекуперація будуть додані окремо."
    )

    st.markdown("#### Психрометрична постановка")

    st.write(
        "При чутливому нагріванні сушильного агента перед камерою "
        "вологовміст не змінюється:"
    )

    st.markdown("**Формула 17.1 — вологовміст після чуттєвого нагрівання**")

    st.latex(
        r"d_{\mathrm{нагр,вих}}"
        r"=d_{\mathrm{зовн}}"
    )

    st.write(
        "Ентальпія вологого повітря на 1 кг сухого повітря:"
    )

    st.markdown("**Формула 17.2 — ентальпія вологого повітря**")

    st.latex(
        r"h=1.006T+d(2501+1.86T)"
    )

    st.write(
        "Потрібна теплова потужність для нагрівання:"
    )

    st.markdown("**Формула 17.3 — теплова потужність нагрівання сушильного агента**")

    st.latex(
        r"\dot Q_{\mathrm{пов}}"
        r"=\dot m_{da}"
        r"\left("
        r"h_{\mathrm{суш}}-h_{\mathrm{зовн}}"
        r"\right)"
    )

    st.write(
        "Оскільки d до і після нагрівання однаковий, це рівнозначно:"
    )

    st.markdown("**Формула 17.4 — еквівалентна форма через різницю температур**")

    st.latex(
        r"\dot Q_{\mathrm{пов}}"
        r"=\dot m_{da}"
        r"(1.006+1.86d)"
        r"(T_{\mathrm{суш}}-T_{\mathrm{зовн}})"
    )

    st.caption(
        "Позначення: Q̇пов — теплова потужність нагрівання повітря, кВт; ṁda — масова витрата сухого повітря, кг/с; "
        "h — ентальпія, кДж/кг сухого повітря; d — вологовміст, кг/кг сухого повітря; Tсуш і Tзовн — температури, °C."
    )

    st.caption(
        "h — кДж/кг сухого повітря; ṁda — кг сухого повітря/с; "
        "тому Q̇пов отримується у кВт."
    )

    st.warning(
        "Tсуш у поточній моделі ще є цільовою заданою температурою "
        f"({float(product['target_drying_temp_c']):.0f} °C), а не температурою, вже "
        "забезпеченою сонячним колектором. Тут визначається "
        "теплову ПОТРЕБУ. На подальших етапах вона буде порівняна "
        "з реально доступною тепловою генерацією."
    )

    if "coupled_drying_profile" not in st.session_state:
        st.warning(
            "Спочатку виконайте етап 15 у вкладці "
            "«Спільний розрахунок сушіння»."
        )

    else:
        stage17_input = st.session_state[
            "coupled_drying_profile"
        ]

        try:
            (
                air_heating_profile,
                air_heating_summary,
            ) = calculate_air_heating_demand_stage17(
                coupled_profile=stage17_input,
                step_minutes=int(model_step_minutes),
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state[
                "air_heating_profile"
            ] = air_heating_profile

            st.session_state[
                "air_heating_summary"
            ] = air_heating_summary

            q1, q2, q3, q4 = st.columns(4)

            q1.metric(
                "Пікова теплова потужність",
                (
                    f"{air_heating_summary['peak_air_heating_power_kw']:.2f} "
                    "кВт"
                ),
            )

            q2.metric(
                "Середня теплова потужність",
                (
                    f"{air_heating_summary['mean_air_heating_power_kw']:.2f} "
                    "кВт"
                ),
            )

            q3.metric(
                "Теплота на нагрівання повітря",
                (
                    f"{air_heating_summary['total_air_heating_energy_kwh']:.2f} "
                    "кВт·год"
                ),
            )

            q4.metric(
                "Тривалість активного нагрівання",
                (
                    f"{air_heating_summary['active_air_heating_hours']:.2f} "
                    "год"
                ),
            )

            s1, s2, s3 = st.columns(3)

            s1.metric(
                "Середній ΔT",
                (
                    f"{air_heating_summary['mean_air_heating_delta_t_c']:.2f} "
                    "°C"
                ),
            )

            s2.metric(
                "Середній Δh",
                (
                    f"{air_heating_summary['mean_air_heating_delta_h_kj_kg_da']:.2f} "
                    "кДж/кг с.п."
                ),
            )

            specific_q = air_heating_summary[
                "specific_air_heating_kwh_per_kg_removed_water"
            ]

            s3.metric(
                "На 1 кг видаленої води",
                (
                    f"{specific_q:.2f} кВт·год/кг"
                    if pd.notna(specific_q)
                    else "—"
                ),
            )

            if air_heating_summary[
                "cooling_intervals"
            ] > 0:
                st.warning(
                    "Є активні інтервали, де температура "
                    "зовнішнього повітря перевищує задану "
                    "температуру сушіння. Для них потреба в "
                    "нагріванні прийнята рівною нулю; окремий "
                    "розрахунок охолодження в цій роботі не "
                    "виконується."
                )

            if (
                air_heating_summary[
                    "max_enthalpy_cp_check_error_kw"
                ]
                > 1e-8
            ):
                st.warning(
                    "Виявлено розбіжність між ентальпійною "
                    "формою та перевіркою cp·ΔT. Перевірте "
                    "психрометричні дані."
                )
            else:
                st.success(
                    "Ентальпійний розрахунок і еквівалентна "
                    "форма через cp·ΔT узгоджуються."
                )

            st.markdown(
                "#### Температура зовнішнього і сушильного повітря"
            )

            temperature_chart = (
                air_heating_profile[
                    [
                        "air_heating_ambient_temp_c",
                        "air_heating_target_temp_c",
                    ]
                ]
                .rename(
                    columns={
                        "air_heating_ambient_temp_c": (
                            "T зовнішнього повітря, °C"
                        ),
                        "air_heating_target_temp_c": (
                            "T сушіння (цільова), °C"
                        ),
                    }
                )
            )

            st.line_chart(
                temperature_chart,
                use_container_width=True,
            )

            st.markdown(
                "#### Потрібна теплова потужність нагрівання повітря"
            )

            st.line_chart(
                air_heating_profile[
                    ["air_heating_power_kw"]
                ].rename(
                    columns={
                        "air_heating_power_kw": (
                            "Q̇пов, кВт"
                        )
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### Накопичена теплота на нагрівання повітря"
            )

            st.line_chart(
                air_heating_profile[
                    ["air_heating_energy_kwh_cumulative"]
                ].rename(
                    columns={
                        "air_heating_energy_kwh_cumulative": (
                            "Qпов,Σ, кВт·год"
                        )
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### Часовий ряд розрахунку"
            )

            stage17_columns = [
                "operating_mode",
                "air_heating_ambient_temp_c",
                "air_heating_target_temp_c",
                "air_heating_delta_t_c",
                "air_heating_humidity_ratio_kg_kg",
                "air_heating_cp_kj_kg_da_k",
                "air_heating_h_ambient_kj_kg_da",
                "air_heating_h_target_kj_kg_da",
                "air_heating_delta_h_kj_kg_da",
                "air_heating_dry_air_mass_flow_kg_h",
                "air_heating_power_kw",
                "air_heating_energy_kwh_interval",
                "air_heating_energy_kwh_cumulative",
                "active_drying_command",
            ]

            existing_stage17_columns = [
                col
                for col in stage17_columns
                if col in air_heating_profile.columns
            ]

            stage17_display = air_heating_profile[existing_stage17_columns].copy().rename(
                columns={
                    "operating_mode": "Режим", "air_heating_ambient_temp_c": "Tзовн, °C",
                    "air_heating_target_temp_c": "Tсуш, °C", "air_heating_delta_t_c": "ΔT, К",
                    "air_heating_humidity_ratio_kg_kg": "d, кг/кг с.п.", "air_heating_cp_kj_kg_da_k": "cₚ,пов, кДж/(кг с.п.·К)",
                    "air_heating_h_ambient_kj_kg_da": "hзовн, кДж/кг с.п.", "air_heating_h_target_kj_kg_da": "hсуш, кДж/кг с.п.",
                    "air_heating_delta_h_kj_kg_da": "Δh, кДж/кг с.п.", "air_heating_dry_air_mass_flow_kg_h": "ṁda, кг/год",
                    "air_heating_power_kw": "Q̇пов, кВт", "air_heating_energy_kwh_interval": "ΔQпов, кВт·год",
                    "air_heating_energy_kwh_cumulative": "Qпов,Σ, кВт·год", "active_drying_command": "Активне сушіння",
                }
            )
            st.dataframe(
                stage17_display,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Завантажити розрахунок нагрівання сушильного агента",
                data=dataframe_to_csv_bytes(
                    air_heating_profile
                ),
                file_name=(
                    "stage17_air_heating_demand.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_stage17_air_heating",
            )

# ---------------------------------------------------------------------
# 13. ЕНЕРГІЯ ФАЗОВОГО ПЕРЕХОДУ ВОДИ
# ---------------------------------------------------------------------
with tab_evaporation:
    st.subheader(
        "Етап 18. Розрахунок теплоти на випаровування вологи"
    )

    st.info(
        "На цьому етапі визначається енергія, фізично пов'язана "
        "з переходом видаленої з продукту води з рідкої фази "
        "у парову. Це окрема енергетична характеристика процесу."
    )

    st.markdown("#### Теплота фазового переходу")

    st.write(
        "Для водяної пари використовується наближене "
        "психрометричне співвідношення:"
    )

    st.markdown("**Формула 18.1 — ентальпія водяної пари**")

    st.latex(
        r"h_g(T)\approx2501+1.86T"
    )

    st.write(
        "Для рідкої води у розглянутому температурному діапазоні:"
    )

    st.markdown("**Формула 18.2 — ентальпія рідкої води**")

    st.latex(
        r"h_f(T)\approx4.186T"
    )

    st.write(
        "Тоді питома теплота пароутворення:"
    )

    st.markdown("**Формула 18.3 — питома теплота пароутворення**")

    st.latex(
        r"h_{fg}(T)"
        r"=h_g-h_f"
        r"\approx2501-2.326T"
    )

    st.write(
        "Енергія фазового переходу в окремій розрахунковій зоні:"
    )

    st.markdown("**Формула 18.4 — теплота фазового переходу в розрахунковій зоні**")

    st.latex(
        r"\Delta Q_{\mathrm{вип},j}"
        r"=\Delta m_{\mathrm{в},j}"
        r"h_{fg}(T_{\mathrm{ref},j})"
    )

    st.write(
        "Середня потужність фазового переходу за один часовий крок:"
    )

    st.markdown("**Формула 18.5 — потужність фазового переходу за часовий крок**")

    st.latex(
        r"\dot Q_{\mathrm{вип},i}"
        r"=\frac{\sum_j\Delta Q_{\mathrm{вип},i,j}}{\Delta t}"
    )

    st.caption(
        "Позначення: hg — ентальпія водяної пари, кДж/кг; hf — ентальпія рідкої води, кДж/кг; hfg — питома теплота пароутворення, кДж/кг; "
        "Δmв — маса випаруваної води, кг; ΔQвип — теплота фазового переходу, кДж; Q̇вип — потужність фазового переходу, кВт."
    )

    st.caption(
        "У п.18 Tref визначається як середня температура сушильного агента в зоні, тому Qвип використовується як діагностична характеристика. "
        "У п.24 теплота пароутворення в динамічному балансі продукту уточнюється за розрахованою Tₚ(t)."
    )

    st.error(
        "Qвип НЕ додається автоматично до Qпов із п.17. "
        "У поточній зональній моделі випаровування вже супроводжується "
        "зміною ентальпії сушильного агента. Просте складання "
        "Qпов + Qвип до формування повного енергетичного балансу "
        "може призвести до подвійного врахування тієї самої енергії."
    )

    if "coupled_drying_profile" not in st.session_state:
        st.warning(
            "Спочатку виконайте етап 15."
        )

    elif "coupled_drying_zone_profile" not in st.session_state:
        st.warning(
            "Для етапу 18 потрібна деталізація по зонах з етапу 15."
        )

    else:
        main18 = st.session_state[
            "coupled_drying_profile"
        ]

        zones18 = st.session_state[
            "coupled_drying_zone_profile"
        ]

        try:
            (
                evaporation_profile,
                evaporation_zone_profile,
                evaporation_summary,
            ) = calculate_evaporation_energy_stage18(
                coupled_profile=main18,
                zone_profile=zones18,
                step_minutes=int(model_step_minutes),
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state[
                "evaporation_energy_profile"
            ] = evaporation_profile

            st.session_state[
                "evaporation_energy_zone_profile"
            ] = evaporation_zone_profile

            st.session_state[
                "evaporation_energy_summary"
            ] = evaporation_summary

            e1, e2, e3, e4 = st.columns(4)

            e1.metric(
                "Випарувано води",
                (
                    f"{evaporation_summary['total_water_evaporated_kg']:.3f} "
                    "кг"
                ),
            )

            e2.metric(
                "Енергія фазового переходу",
                (
                    f"{evaporation_summary['total_evaporation_energy_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            e3.metric(
                "Пікова потужність випаровування",
                (
                    f"{evaporation_summary['peak_evaporation_power_kw']:.2f} "
                    "кВт"
                ),
            )

            e4.metric(
                "Середня потужність випаровування",
                (
                    f"{evaporation_summary['mean_evaporation_power_kw']:.2f} "
                    "кВт"
                ),
            )

            e5, e6, e7 = st.columns(3)

            e5.metric(
                "Середня Tref",
                (
                    f"{evaporation_summary['weighted_mean_reference_temp_c']:.2f} "
                    "°C"
                ),
            )

            e6.metric(
                "Середня hfg",
                (
                    f"{evaporation_summary['weighted_mean_latent_heat_kj_kg']:.1f} "
                    "кДж/кг"
                ),
            )

            e7.metric(
                "На 1 кг випаруваної води",
                (
                    f"{evaporation_summary['specific_evaporation_energy_kwh_per_kg']:.3f} "
                    "кВт·год/кг"
                ),
            )

            if (
                evaporation_summary[
                    "max_water_balance_error_kg"
                ]
                <= 1e-9
            ):
                st.success(
                    "Маса води у розрахунку фазового переходу "
                    "повністю узгоджується з масою води, видаленою "
                    "у зональній моделі етапу 15."
                )
            else:
                st.warning(
                    "Виявлено розбіжність між масою води у п.15 "
                    "і п.18. Максимальна похибка за інтервал: "
                    f"{evaporation_summary['max_water_balance_error_kg']:.6f} кг."
                )

            st.markdown(
                "#### Потужність фазового переходу"
            )

            st.line_chart(
                evaporation_profile[
                    ["evaporation_power_kw"]
                ].rename(
                    columns={
                        "evaporation_power_kw": (
                            "Q̇вип, кВт"
                        )
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### Накопичена енергія фазового переходу"
            )

            st.line_chart(
                evaporation_profile[
                    ["evaporation_energy_kwh_cumulative"]
                ].rename(
                    columns={
                        "evaporation_energy_kwh_cumulative": (
                            "Qвип,Σ, кВт·год"
                        )
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### Референсна температура та питома теплота пароутворення"
            )

            ref_chart = evaporation_profile[
                [
                    "evaporation_reference_temp_c",
                    "latent_heat_vaporization_kj_kg",
                ]
            ]

            evaporation_display = evaporation_profile[
                [
                    "operating_mode", "actual_water_removed_interval_kg", "evaporation_water_removed_kg",
                    "evaporation_reference_temp_c", "latent_heat_vaporization_kj_kg", "evaporation_power_kw",
                    "evaporation_energy_kwh", "evaporation_energy_kwh_cumulative", "evaporation_water_balance_error_kg",
                ]
            ].copy().rename(
                columns={
                    "operating_mode": "Режим", "actual_water_removed_interval_kg": "Δmв за п.15, кг",
                    "evaporation_water_removed_kg": "Δmв для Qвип, кг", "evaporation_reference_temp_c": "Tref, °C",
                    "latent_heat_vaporization_kj_kg": "hfg, кДж/кг", "evaporation_power_kw": "Q̇вип, кВт",
                    "evaporation_energy_kwh": "ΔQвип, кВт·год", "evaporation_energy_kwh_cumulative": "Qвип,Σ, кВт·год",
                    "evaporation_water_balance_error_kg": "Нев'язка водного балансу, кг",
                }
            )
            st.dataframe(
                evaporation_display,
                use_container_width=True,
                hide_index=True,
            )

            st.markdown(
                "#### Деталізація фазового переходу по зонах"
            )

            evaporation_zone_display = evaporation_zone_profile[
                [
                    "time_position", "zone", "actual_water_removed_total_kg", "air_inlet_temp_c", "air_outlet_temp_c",
                    "evaporation_reference_temp_c", "liquid_water_enthalpy_kj_kg", "water_vapour_enthalpy_kj_kg",
                    "latent_heat_vaporization_kj_kg", "evaporation_energy_kwh", "evaporation_power_kw",
                ]
            ].copy().rename(
                columns={
                    "time_position": "Крок", "zone": "Зона", "actual_water_removed_total_kg": "Δmв, кг",
                    "air_inlet_temp_c": "Tпов,вх, °C", "air_outlet_temp_c": "Tпов,вих, °C",
                    "evaporation_reference_temp_c": "Tref, °C", "liquid_water_enthalpy_kj_kg": "hf, кДж/кг",
                    "water_vapour_enthalpy_kj_kg": "hg, кДж/кг", "latent_heat_vaporization_kj_kg": "hfg, кДж/кг",
                    "evaporation_energy_kwh": "ΔQвип, кВт·год", "evaporation_power_kw": "Q̇вип, кВт",
                }
            )
            st.dataframe(
                evaporation_zone_display,
                use_container_width=True,
                hide_index=True,
            )

            st.download_button(
                "Завантажити розрахунок теплоти випаровування",
                data=dataframe_to_csv_bytes(
                    evaporation_profile
                ),
                file_name=(
                    "stage18_evaporation_energy.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_stage18_evaporation",
            )

            st.download_button(
                "Завантажити деталізацію випаровування по зонах",
                data=dataframe_to_csv_bytes(
                    evaporation_zone_profile
                ),
                file_name=(
                    "stage18_evaporation_energy_zones.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_stage18_evaporation_zones",
            )

# ---------------------------------------------------------------------
# 14. НАГРІВАННЯ ПРОДУКТУ
# ---------------------------------------------------------------------
with tab_product_heating:
    st.subheader(
        "Етап 19. Розрахунок теплоти на нагрівання продукту"
    )

    st.info(
        "На цьому етапі не задається штучна динамічна температура "
        "продукту. Для розрахунку Tₚ(t) потрібні коефіцієнт "
        "теплообміну повітря–продукт, питома поверхня та інші "
        "параметри повної системи з п.14. Натомість тут "
        "визначається прозора розрахункова теплота, необхідна "
        "для нагрівання початкового вологого продукту від Tₚ,0 "
        "до вибраної референсної температури Tₚ,ref."
    )

    st.markdown("#### Теплоємність вологого продукту")

    st.markdown("**Формула 19.1 — питома теплоємність вологого продукту**")

    st.latex(
        r"c_{p,\mathrm{прод}}"
        r"=(1-W)c_{p,\mathrm{сух}}"
        r"+Wc_{p,\mathrm{в}}"
    )

    st.write(
        "де W — масова частка води на вологій основі."
    )

    st.markdown("**Довідкове значення 19.2 — теплоємність сухої речовини**")

    st.latex(
        r"c_{p,\mathrm{сух}}=" + f"{MAT['cp']:.3f}" + r"\ "
        r"\mathrm{kJ/(kg\cdot K)}"
    )

    st.markdown("**Довідкове значення 19.3 — теплоємність води**")

    st.latex(
        r"c_{p,\mathrm{в}}=4.186\ "
        r"\mathrm{kJ/(kg\cdot K)}"
    )

    if MAT['key'] == 'apple':
        st.caption('Для сухої речовини яблук — вуглеводи за Choi–Okos за 40 °C: 1,5488 + 1,9625·10⁻³T − 5,94·10⁻⁶T² = 1,62 кДж/(кг·К).')
    else:
        st.caption(
            "Для сухої речовини пшениці використано значення "
            "1,550 кДж/(кг·К) за Kharchenko, Chornyi & Sharan (2020), "
            "Ukrainian Journal of Food Science, 8(1), 58–67, "
            "DOI 10.24263/2310-1008-2020-8-1-7."
        )

    st.markdown("#### Розрахункова теплота")

    st.markdown("**Формула 19.4 — теплота на нагрівання початкової партії продукту**")

    st.latex(
        r"Q_{\mathrm{прод,нагр}}"
        r"=\left("
        r"m_{\mathrm{сух}}c_{p,\mathrm{сух}}"
        r"+m_{\mathrm{в},0}c_{p,\mathrm{в}}"
        r"\right)"
        r"\left(T_{p,\mathrm{ref}}-T_{p,0}\right)"
    )

    st.write(
        "Це еквівалентно формі "
        "Q = m₀ cₚ,волог ΔT для початкового вологого продукту."
    )

    st.warning(
        "Цей розрахунок є енергетичною оцінкою, а не прогнозом "
        "фактичної температурної траєкторії продукту. Значення "
        "Tₚ,ref можна трактувати як розрахунковий температурний "
        "рівень для оцінки теплота на нагрівання. За замовчуванням "
        "використовується цільова температура сушильного агента "
        "40 °C, тобто верхня консервативна оцінка для поточного етапу."
    )

    if "coupled_drying_profile" not in st.session_state:
        st.warning(
            "Спочатку виконайте етап 15."
        )
    else:
        coupled19 = st.session_state[
            "coupled_drying_profile"
        ]

        # Initial product temperature: by default equal to the ambient
        # temperature at the start of the process. User can override it.
        if (
            "T2M" in coupled19.columns
            and pd.notna(
                pd.to_numeric(
                    coupled19["T2M"],
                    errors="coerce",
                ).iloc[0]
            )
        ):
            default_initial_product_temp = float(
                pd.to_numeric(
                    coupled19["T2M"],
                    errors="coerce",
                ).iloc[0]
            )
        else:
            default_initial_product_temp = 20.0

        max_product_temp = float(
            product.get(
                "max_product_temp_c",
                product["target_drying_temp_c"],
            )
        )

        default_reference_temp = min(
            float(product["target_drying_temp_c"]),
            max_product_temp,
        )

        c1, c2 = st.columns(2)

        with c1:
            initial_product_temp_c = st.number_input(
                "Початкова температура продукту Tₚ,0, °C",
                min_value=-20.0,
                max_value=float(max_product_temp),
                value=float(default_initial_product_temp),
                step=0.5,
                format="%.2f",
                key="stage19_initial_product_temp_c",
            )

        with c2:
            min_reference_temp = float(
                initial_product_temp_c
            )

            safe_default_reference = max(
                min_reference_temp,
                float(default_reference_temp),
            )

            reference_product_temp_c = st.number_input(
                "Референсна температура продукту Tₚ,ref, °C",
                min_value=min_reference_temp,
                max_value=float(max_product_temp),
                value=float(safe_default_reference),
                step=0.5,
                format="%.2f",
                key="stage19_reference_product_temp_c",
            )

        if (
            abs(
                initial_product_temp_c
                - default_initial_product_temp
            )
            < 1e-9
        ):
            st.caption(
                "Початкову температуру автоматично прийнято рівною "
                "температурі зовнішнього повітря на початку процесу. "
                "Якщо фактична температура продукту перед завантаженням "
                "відома, її слід ввести вручну."
            )

        balance19 = calculate_mass_balance(
            float(initial_mass_kg),
            float(product["initial_moisture_pct"]),
            float(product["final_moisture_pct"]),
        )

        if "drying_performance_summary" in st.session_state:
            active_hours19 = float(
                st.session_state[
                    "drying_performance_summary"
                ]["actual_active_hours"]
            )
        else:
            active_hours19 = float(
                (
                    coupled19[
                        "actual_water_removed_interval_kg"
                    ] > 0
                ).sum()
                * int(model_step_minutes)
                / 60.0
            )

        try:
            (
                product_heat_profile,
                product_heat_sensitivity,
                product_heat_summary,
            ) = calculate_product_sensible_heat_stage19(
                coupled_profile=coupled19,
                dry_matter_cp_kj_kg_k=MAT['cp'],
                dry_matter_kg=float(
                    balance19["dry_matter_kg"]
                ),
                initial_total_mass_kg=float(
                    initial_mass_kg
                ),
                initial_x_db=float(
                    balance19["initial_dry_basis"]
                ),
                target_x_db=float(
                    balance19["final_dry_basis"]
                ),
                initial_product_temp_c=float(
                    initial_product_temp_c
                ),
                reference_product_temp_c=float(
                    reference_product_temp_c
                ),
                active_drying_hours=float(
                    active_hours19
                ),
            )
        except Exception as exc:
            st.error(str(exc))
        else:
            st.session_state[
                "product_heating_profile"
            ] = product_heat_profile

            st.session_state[
                "product_heating_sensitivity"
            ] = product_heat_sensitivity

            st.session_state[
                "product_heating_summary"
            ] = product_heat_summary

            p1, p2, p3, p4 = st.columns(4)

            p1.metric(
                "cₚ початкового продукту",
                (
                    f"{product_heat_summary['initial_wet_product_cp_kj_kg_k']:.3f} "
                    "кДж/(кг·К)"
                ),
            )

            p2.metric(
                "cₚ при кінцевій вологості",
                (
                    f"{product_heat_summary['final_wet_product_cp_kj_kg_k']:.3f} "
                    "кДж/(кг·К)"
                ),
            )

            p3.metric(
                "ΔT продукту",
                (
                    f"{product_heat_summary['delta_t_c']:.2f} °C"
                ),
            )

            p4.metric(
                "Теплота на нагрівання продукту",
                (
                    f"{product_heat_summary['total_initial_product_sensible_heat_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            q1, q2, q3, q4 = st.columns(4)

            q1.metric(
                "Нагрівання сухої речовини",
                (
                    f"{product_heat_summary['dry_matter_sensible_heat_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            q2.metric(
                "Нагрівання всієї початкової води",
                (
                    f"{product_heat_summary['initial_water_sensible_heat_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            q3.metric(
                "З них вода, що буде випарувана",
                (
                    f"{product_heat_summary['removed_water_sensible_heat_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            q4.metric(
                "Еквівалентна середня потужність",
                (
                    f"{product_heat_summary['equivalent_mean_power_kw']:.3f} "
                    "кВт"
                ),
            )

            st.caption(
                "Еквівалентна середня потужність = Qₚ,нагр / "
                "фактичний активний час сушіння. Це лише нормалізація "
                "енергії за часом, а не реальна Q̇p(t)."
            )

            st.markdown(
                "#### Зміна питомої теплоємності продукту під час сушіння"
            )

            st.line_chart(
                product_heat_profile[
                    ["product_specific_heat_kj_kg_k"]
                ].rename(
                    columns={
                        "product_specific_heat_kj_kg_k": (
                            "cₚ продукту, кДж/(кг·К)"
                        )
                    }
                ),
                use_container_width=True,
            )

            st.markdown(
                "#### Чутливість Qₚ,sens до вибраної Tₚ,ref"
            )

            sensitivity_chart = (
                product_heat_sensitivity
                .set_index("product_reference_temp_c")[
                    ["product_sensible_heat_kwh"]
                ]
                .rename(
                    columns={
                        "product_sensible_heat_kwh": (
                            "Qₚ,sens, кВт·год"
                        )
                    }
                )
            )

            st.line_chart(
                sensitivity_chart,
                use_container_width=True,
            )

            st.markdown(
                "#### Складові теплоти на нагрівання продукту"
            )

            decomposition_df = pd.DataFrame(
                {
                    "Складова": [
                        "Суха речовина",
                        "Вся початкова вода",
                        "Вода, що залишається у кінцевому продукті",
                        "Вода, що буде випарувана",
                    ],
                    "Енергія, кВт·год": [
                        product_heat_summary[
                            "dry_matter_sensible_heat_kwh"
                        ],
                        product_heat_summary[
                            "initial_water_sensible_heat_kwh"
                        ],
                        (
                            product_heat_summary[
                                "final_product_sensible_heat_kwh"
                            ]
                            - product_heat_summary[
                                "dry_matter_sensible_heat_kwh"
                            ]
                        ),
                        product_heat_summary[
                            "removed_water_sensible_heat_kwh"
                        ],
                    ],
                }
            )

            st.dataframe(
                decomposition_df,
                use_container_width=True,
                hide_index=True,
            )

            st.caption(
                "Qпрод,нагр, Qвип і Qпов мають різний фізичний зміст і не сумуються безпосередньо. "
                "Їх узгодження виконується у зведеному тепловому балансі п.23–24."
            )

            st.download_button(
                "Завантажити теплофізичний профіль продукту",
                data=dataframe_to_csv_bytes(
                    product_heat_profile
                ),
                file_name=(
                    "stage19_product_thermophysical_profile.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_stage19_product_profile",
            )

            st.download_button(
                "Завантажити чутливість теплоти до температури",
                data=dataframe_to_csv_bytes(
                    product_heat_sensitivity
                ),
                file_name=(
                    "stage19_product_heating_sensitivity.csv"
                ),
                mime="text/csv",
                use_container_width=True,
                key="download_stage19_sensitivity",
            )

# ---------------------------------------------------------------------
# 15. ТЕПЛОВА ЄМНІСТЬ І СКЛАД КОНСТРУКЦІЙ СУШИЛЬНОЇ КАМЕРИ
# ---------------------------------------------------------------------
with tab_construction_heating:
    st.subheader(
        "Етап 20. Конструкція та теплова ємність сушильної камери"
    )

    st.info(
        "Конструкція сушильної камери задається в п.20. Активні шари огородження "
        "використовуються в п.21 для розрахунку термічного опору та U. Лотки, рама "
        "та інші внутрішні елементи враховуються в тепловій ємності, але не в опорі стінки."
    )

    st.markdown("**Формула 20.1 — маса конструктивного елемента**")

    st.latex(
        r"m_i=\rho_i A_i\delta_i"
    )

    st.markdown("**Формула 20.2 — сумарна теплова ємність конструкції**")

    st.latex(
        r"C_{\mathrm{констр}}=\sum_i m_i c_{p,i}"
    )

    st.write(
        "Для шарів огородження додатково зберігається "
        "теплопровідність λ, яка використовується вже в п.21:"
    )

    st.markdown("**Формула 20.3 — термічний опір матеріального шару**")

    st.latex(
        r"R_{\mathrm{шар},i}=\frac{\delta_i}{\lambda_i}"
    )

    st.caption(
        "Позначення: mᵢ — маса елемента, кг; ρᵢ — густина, кг/м³; Aᵢ — площа, м²; δᵢ — товщина, м; "
        "cₚ,ᵢ — питома теплоємність, кДж/(кг·К); Cконстр — сумарна теплова ємність, кДж/К; λᵢ — теплопровідність, Вт/(м·К); Rшар,ᵢ — опір шару, м²·К/Вт."
    )

    st.warning(
        "Кількість шарів повинна відповідати фактичній конструкції. "
        "Другий металевий лист, двері або інша окрема ділянка "
        "не додаються програмою автоматично. Якщо вони реально є, "
        "їх потрібно описати тут."
    )

    st.markdown("#### Введення конструкції")

    st.caption(
        "Усі поля знаходяться у формі: зміни застосовуються лише "
        "після натискання «Зберегти дані п.20». "
        "Дробові числа в таблиці вводяться із комою (браузер українською); із крапкою залишиться попереднє значення."
    )

    construction_mass_mode = st.radio(
        "Спосіб визначення маси",
        options=[
            "Розрахувати масу за геометрією і густиною",
            "Ввести фактичну масу елементів",
        ],
        index=0,
        key="stage20_construction_mass_mode_v4",
    )

    # Keep the last VALID saved construction available, even when the user
    # switches between geometry-based and direct-mass input modes.
    components20 = st.session_state.get(
        "stage20_saved_components_active"
    )
    stage20_saved_now = False
    stage20_save_error = None

    if "dryer_geometry" in st.session_state:
        geometry20 = st.session_state["dryer_geometry"]

        chamber_l20 = float(
            geometry20.get("chamber_length_m", 0.0)
        )
        chamber_w20 = float(
            geometry20.get("chamber_width_m", 0.0)
        )
        chamber_h20 = float(
            geometry20.get("chamber_height_m", 0.0)
        )

        enclosure_area20 = (
            2.0
            * (
                chamber_l20 * chamber_w20
                + chamber_l20 * chamber_h20
                + chamber_w20 * chamber_h20
            )
        )

        trays_area20 = float(
            geometry20.get(
                "total_drying_area_m2",
                0.0,
            )
        )
    else:
        enclosure_area20 = 0.0
        trays_area20 = 0.0

    if (
        construction_mass_mode
        == "Розрахувати масу за геометрією і густиною"
    ):
        if "dryer_geometry" not in st.session_state:
            st.warning(
                "Спочатку задайте геометрію сушильної камери "
                "у вкладці 6."
            )
        else:
            g1, g2 = st.columns(2)

            g1.metric(
                "Геометрична площа 6 поверхонь камери",
                f"{enclosure_area20:.3f} м²",
            )

            g2.metric(
                "Сумарна площа сушильних лотків",
                f"{trays_area20:.3f} м²",
            )

            default_geometry20 = pd.DataFrame(
                [
                    {
                        "include": True,
                        "element_role": "Шар огородження",
                        "assembly": "Основне огородження",
                        "component": "AISI 304, внутрішній лист",
                        "area_m2": enclosure_area20,
                        "thickness_mm": 0.8,
                        "density_kg_m3": 7900.0,
                        "cp_kj_kg_k": 0.5,
                        "thermal_conductivity_w_m_k": 15.0,
                        "source_note": "Пропозиція: Outokumpu Core 304; товщина — припущення",
                    },
                    {
                        "include": True,
                        "element_role": "Шар огородження",
                        "assembly": "Основне огородження",
                        "component": "Теплоізоляція, мінеральна вата",
                        "area_m2": enclosure_area20,
                        "thickness_mm": 50.0,
                        "density_kg_m3": 40.0,
                        "cp_kj_kg_k": 1.03,
                        "thermal_conductivity_w_m_k": 0.037,
                        "source_note": "Пропозиція: Knauf Power-TEK FM 040; товщина — припущення",
                    },
                    {
                        "include": True,
                        "element_role": "Шар огородження",
                        "assembly": "Основне огородження",
                        "component": "AISI 304, зовнішній лист",
                        "area_m2": enclosure_area20,
                        "thickness_mm": 0.8,
                        "density_kg_m3": 7900.0,
                        "cp_kj_kg_k": 0.5,
                        "thermal_conductivity_w_m_k": 15.0,
                        "source_note": "Пропозиція: Outokumpu Core 304; товщина — припущення",
                    },
                    {
                        "include": True,
                        "element_role": "Внутрішній елемент",
                        "assembly": "",
                        "component": "Лотки",
                        "area_m2": trays_area20,
                        "thickness_mm": 0.6,
                        "density_kg_m3": 7900.0,
                        "cp_kj_kg_k": 0.5,
                        "thermal_conductivity_w_m_k": 15.0,
                        "source_note": "Пропозиція: AISI 304, еквівалентна товщина 0,6 мм — припущення",
                    },
                    {
                        "include": False,
                        "element_role": "Внутрішній елемент",
                        "assembly": "",
                        "component": "Рама / інше",
                        "area_m2": 0.0,
                        "thickness_mm": 0.0,
                        "density_kg_m3": 0.0,
                        "cp_kj_kg_k": 0.0,
                        "thermal_conductivity_w_m_k": 0.0,
                        "source_note": "",
                    },
                ]
            )

            old_geometry20 = st.session_state.get(
                "stage20_saved_geometry_components_raw",
                default_geometry20,
            )

            geometry_form_source20 = (
                upgrade_stage20_components_for_linkage(
                    old_geometry20
                )
            )

            st.caption(
                "Таблицю вже заповнено пропозицією. Заміни значення на дані "
                "своєї конструкції та натисни «Зберегти дані п.20». "
                "Раму ввімкни, коли відомі її площа, товщина й матеріал."
            )

            with st.form(
                "stage20_geometry_input_form_v4",
                clear_on_submit=False,
            ):
                geometry_editor20 = st.data_editor(
                    geometry_form_source20,
                    num_rows="dynamic",
                    width="stretch",
                    hide_index=True,
                    key="stage20_geometry_components_editor_v4",
                    column_config={
                        "include": st.column_config.CheckboxColumn(
                            "Враховувати",
                        ),
                        "element_role": st.column_config.SelectboxColumn(
                            "Роль елемента",
                            options=[
                                "Шар огородження",
                                "Внутрішній елемент",
                            ],
                            required=True,
                        ),
                        "assembly": st.column_config.TextColumn(
                            "Вузол огородження",
                            help=(
                                "Для послідовних шарів однієї стінки "
                                "вкажіть однакову назву. Окремі двері "
                                "задавайте окремим вузлом."
                            ),
                        ),
                        "component": st.column_config.TextColumn(
                            "Елемент / матеріал",
                        ),
                        "area_m2": st.column_config.NumberColumn(
                            "A, м²",
                            min_value=0.0,
                            step=0.01,
                            format="%.3f",
                        ),
                        "thickness_mm": st.column_config.NumberColumn(
                            "δ, мм",
                            min_value=0.0,
                            step=0.01,
                            format="%.2f",
                        ),
                        "density_kg_m3": st.column_config.NumberColumn(
                            "ρ, кг/м³",
                            min_value=0.0,
                            step=0.01,
                            format="%.2f",
                        ),
                        "cp_kj_kg_k": st.column_config.NumberColumn(
                            "cₚ, кДж/(кг·К)",
                            min_value=0.0,
                            step=0.001,
                            format="%.3f",
                        ),
                        "thermal_conductivity_w_m_k": (
                            st.column_config.NumberColumn(
                                "λ, Вт/(м·К)",
                                min_value=0.0,
                                step=0.001,
                                format="%.4f",
                                help=(
                                    "Потрібна для шарів огородження "
                                    "у п.21. Для лотків/рами може "
                                    "залишатися 0."
                                ),
                            )
                        ),
                        "source_note": st.column_config.TextColumn(
                            "Джерело / примітка",
                        ),
                    },
                )

                geometry_submit20 = st.form_submit_button(
                    "Зберегти дані п.20",
                    type="primary",
                    use_container_width=True,
                )

            if geometry_submit20:
                geometry_saved20 = (
                    upgrade_stage20_components_for_linkage(
                        geometry_editor20
                    )
                )

                geometry_saved20["mass_kg"] = (
                    pd.to_numeric(
                        geometry_saved20["area_m2"],
                        errors="coerce",
                    ).fillna(0.0)
                    * (
                        pd.to_numeric(
                            geometry_saved20["thickness_mm"],
                            errors="coerce",
                        ).fillna(0.0)
                        / 1000.0
                    )
                    * pd.to_numeric(
                        geometry_saved20["density_kg_m3"],
                        errors="coerce",
                    ).fillna(0.0)
                )

                try:
                    save_validated_construction_stage20(
                        geometry_saved20,
                        construction_mass_mode,
                        raw_geometry_df=geometry_editor20,
                    )
                except (ValueError, KeyError, TypeError) as exc:
                    stage20_save_error = str(exc)
                else:
                    stage20_saved_now = True

            if (
                st.session_state.get(
                    "stage20_saved_mass_mode"
                )
                == construction_mass_mode
                and "stage20_saved_geometry_components"
                in st.session_state
            ):
                components20 = (
                    upgrade_stage20_components_for_linkage(
                        st.session_state[
                            "stage20_saved_geometry_components"
                        ]
                    )
                )

    else:
        default_direct20 = pd.DataFrame(
            [
                {
                    "include": False,
                    "element_role": "Внутрішній елемент",
                    "assembly": "",
                    "component": "Елемент",
                    "mass_kg": 0.0,
                    "cp_kj_kg_k": 0.0,
                    "area_m2": 0.0,
                    "thickness_mm": 0.0,
                    "thermal_conductivity_w_m_k": 0.0,
                    "source_note": "",
                },
            ]
        )

        old_direct20 = st.session_state.get(
            "stage20_saved_direct_components",
            default_direct20,
        )

        direct_form_source20 = (
            upgrade_stage20_components_for_linkage(
                old_direct20
            )
        )

        st.caption(
            "Якщо елемент є шаром огородження, для зв'язку з п.21 "
            "потрібно також вказати A, δ і λ. Для внутрішніх елементів "
            "ці поля можуть залишатися нульовими."
        )

        with st.form(
            "stage20_direct_input_form_v4",
            clear_on_submit=False,
        ):
            direct_editor20 = st.data_editor(
                direct_form_source20,
                num_rows="dynamic",
                width="stretch",
                hide_index=True,
                key="stage20_direct_components_editor_v4",
                column_config={
                    "include": st.column_config.CheckboxColumn(
                        "Враховувати",
                    ),
                    "element_role": st.column_config.SelectboxColumn(
                        "Роль елемента",
                        options=[
                            "Шар огородження",
                            "Внутрішній елемент",
                        ],
                        required=True,
                    ),
                    "assembly": st.column_config.TextColumn(
                        "Вузол огородження",
                    ),
                    "component": st.column_config.TextColumn(
                        "Елемент / матеріал",
                    ),
                    "mass_kg": st.column_config.NumberColumn(
                        "m, кг",
                        min_value=0.0,
                        step=0.01,
                        format="%.3f",
                    ),
                    "cp_kj_kg_k": st.column_config.NumberColumn(
                        "cₚ, кДж/(кг·К)",
                        min_value=0.0,
                        step=0.001,
                        format="%.3f",
                    ),
                    "area_m2": st.column_config.NumberColumn(
                        "A, м²",
                        min_value=0.0,
                        step=0.01,
                        format="%.3f",
                    ),
                    "thickness_mm": st.column_config.NumberColumn(
                        "δ, мм",
                        min_value=0.0,
                        step=0.01,
                        format="%.2f",
                    ),
                    "thermal_conductivity_w_m_k": (
                        st.column_config.NumberColumn(
                            "λ, Вт/(м·К)",
                            min_value=0.0,
                            step=0.001,
                            format="%.4f",
                        )
                    ),
                    "source_note": st.column_config.TextColumn(
                        "Джерело / примітка",
                    ),
                },
            )

            direct_submit20 = st.form_submit_button(
                "Зберегти дані п.20",
                type="primary",
                use_container_width=True,
            )

        if direct_submit20:
            direct_saved20 = (
                upgrade_stage20_components_for_linkage(
                    direct_editor20
                )
            )

            try:
                save_validated_construction_stage20(
                    direct_saved20,
                    construction_mass_mode,
                )
            except (ValueError, KeyError, TypeError) as exc:
                stage20_save_error = str(exc)
            else:
                stage20_saved_now = True

        if (
            st.session_state.get(
                "stage20_saved_mass_mode"
            )
            == construction_mass_mode
            and "stage20_saved_direct_components"
            in st.session_state
        ):
            components20 = (
                upgrade_stage20_components_for_linkage(
                    st.session_state[
                        "stage20_saved_direct_components"
                    ]
                )
            )

    if stage20_save_error is not None:
        st.error(
            "Дані п.20 НЕ збережено: " + stage20_save_error
        )
        st.caption(
            "Перевірте колонку «Враховувати» та додатні значення "
            "маси (або A, δ, ρ) і питомої теплоємності cₚ "
            "для кожного активного рядка."
        )

    if stage20_saved_now:
        st.success(
            "Дані п.20 перевірено, теплову ємність розраховано "
            "та результати збережено для наступних етапів."
        )

    if (
        components20 is not None
        and st.session_state.get("stage20_saved_mass_mode")
        != construction_mass_mode
    ):
        st.info(
            "Спосіб введення змінено. Поки ви не збережете коректні "
            "дані в новому режимі, розрахунок використовує "
            "останню успішно збережену конструкцію."
        )

    if components20 is None:
        st.info(
            "Заповніть потрібні поля та натисніть "
            "«Зберегти дані п.20»."
        )

    else:
        try:
            (
                construction_result20,
                construction_summary20,
            ) = calculate_construction_thermal_capacity_stage20(
                components_df=components20,
            )

        except Exception as exc:
            st.error(
                "Розрахунок теплової ємності п.20 не виконано: "
                + str(exc)
            )
            st.session_state.pop(
                "construction_thermal_capacity_components", None
            )
            st.session_state.pop(
                "construction_thermal_capacity_summary", None
            )

        else:
            st.session_state[
                "construction_thermal_capacity_components"
            ] = construction_result20

            st.session_state[
                "construction_thermal_capacity_summary"
            ] = construction_summary20

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Маса врахованих конструкцій",
                (
                    f"{construction_summary20['total_construction_mass_kg']:.2f} "
                    "кг"
                ),
            )

            c2.metric(
                "Σmcₚ",
                (
                    f"{construction_summary20['total_thermal_capacity_kj_k']:.2f} "
                    "кДж/К"
                ),
            )

            c3.metric(
                "Теплова ємність",
                (
                    f"{construction_summary20['energy_per_1k_kwh']:.4f} "
                    "кВт·год/К"
                ),
            )

            c4.metric(
                "Середньозважене cₚ",
                (
                    f"{construction_summary20['weighted_cp_kj_kg_k']:.3f} "
                    "кДж/(кг·К)"
                ),
            )

            st.markdown(
                "#### Збережені елементи конструкції"
            )

            display_cols20 = [
                "element_role",
                "assembly",
                "component",
                "area_m2",
                "thickness_mm",
                "mass_kg",
                "density_kg_m3",
                "cp_kj_kg_k",
                "thermal_conductivity_w_m_k",
                "thermal_capacity_kj_k",
                "source_note",
            ]

            existing_cols20 = [
                col
                for col in display_cols20
                if col in construction_result20.columns
            ]

            stage20_display = construction_result20.loc[
                construction_result20["include"],
                existing_cols20,
            ].copy()

            stage20_display = stage20_display.rename(
                columns={
                    "element_role": "Роль елемента",
                    "assembly": "Вузол огородження",
                    "component": "Елемент / матеріал",
                    "area_m2": "A, м²",
                    "thickness_mm": "δ, мм",
                    "mass_kg": "m, кг",
                    "density_kg_m3": "ρ, кг/м³",
                    "cp_kj_kg_k": "cₚ, кДж/(кг·К)",
                    "thermal_conductivity_w_m_k": "λ, Вт/(м·К)",
                    "thermal_capacity_kj_k": "Cᵢ, кДж/К",
                    "source_note": "Джерело / примітка",
                }
            )

            st.dataframe(
                stage20_display,
                width="stretch",
                hide_index=True,
            )

            try:
                (
                    envelope_layers20,
                    envelope_assemblies20,
                ) = build_envelope_assemblies_stage21(
                    construction_result20
                )

            except Exception as exc:
                st.info(
                    "Теплова ємність п.20 розрахована. "
                    "Для автоматичного переходу до п.21: "
                    + str(exc)
                )

            else:
                st.session_state[
                    "stage20_envelope_layers"
                ] = envelope_layers20

                st.session_state[
                    "stage20_envelope_assemblies"
                ] = envelope_assemblies20

                st.markdown(
                    "#### Що автоматично передається в п.21"
                )

                stage20_to21_display = envelope_assemblies20[
                    [
                        "assembly",
                        "area_m2",
                        "layer_count",
                        "r_layers_m2_k_w",
                        "u_layers_w_m2_k",
                    ]
                ].copy().rename(
                    columns={
                        "assembly": "Вузол огородження",
                        "area_m2": "A, м²",
                        "layer_count": "Кількість шарів",
                        "r_layers_m2_k_w": "Rшарів, м²·К/Вт",
                        "u_layers_w_m2_k": "1/Rшарів, Вт/(м²·К)",
                    }
                )

                st.dataframe(
                    stage20_to21_display,
                    width="stretch",
                    hide_index=True,
                )

                st.caption(
                    "1/Rшарів показано лише як характеристику "
                    "теплопровідності пакета шарів. Це ще не повний "
                    "U від внутрішнього повітря до зовнішнього, "
                    "бо поверхневі опори не включені."
                )

            st.download_button(
                "Завантажити дані конструкції",
                data=dataframe_to_csv_bytes(
                    construction_result20
                ),
                file_name=(
                    "stage20_construction_and_capacity.csv"
                ),
                mime="text/csv",
                width="stretch",
                key="download_stage20_capacity_v4",
            )

# ---------------------------------------------------------------------
# 16. ТЕПЛОВІ ВТРАТИ СУШИЛЬНОЇ КАМЕРИ
# ---------------------------------------------------------------------
with tab_heat_losses:
    st.subheader(
        "Етап 21. Теплопередача через огородження та теплові втрати"
    )

    st.info(
        "П.21 повністю використовує дані попередніх етапів. "
        "Шари та їх R беруться з п.20; внутрішня швидкість повітря "
        "визначається з витрати вентилятора і перерізу камери; "
        "зовнішня швидкість — з NASA POWER WS10M. "
        "hвн, hзовн та U вручну не задаються."
    )

    st.markdown("#### Розрахункова схема")

    st.markdown("**Формула 21.1 — критерій Рейнольдса для обтікання огородження**")

    st.latex(
        r"\mathrm{Re}_L="
        r"\frac{\rho V L}{\mu}"
    )

    st.markdown("**Формула 21.2 — середній критерій Нуссельта, ламінарний режим**")

    st.latex(
        r"\overline{\mathrm{Nu}}_L="
        r"0.664\,\mathrm{Re}_L^{1/2}"
        r"\mathrm{Pr}^{1/3},"
        r"\qquad \mathrm{Re}_L\le5\cdot10^5"
    )

    st.markdown("**Формула 21.3 — середній критерій Нуссельта, турбулентний/перехідний режим**")

    st.latex(
        r"\overline{\mathrm{Nu}}_L="
        r"\left(0.037\,\mathrm{Re}_L^{0.8}-871\right)"
        r"\mathrm{Pr}^{1/3},"
        r"\qquad \mathrm{Re}_L>5\cdot10^5"
    )

    st.markdown("**Формула 21.4 — коефіцієнт поверхневого теплообміну**")

    st.latex(
        r"h=\frac{\overline{\mathrm{Nu}}_L\,\lambda_{\mathrm{air}}}{L}"
    )

    st.markdown("**Формула 21.5 — коефіцієнт теплопередачі огородження**")

    st.latex(
        r"U_j(t)=\left["
        r"\frac{1}{h_{\mathrm{вн}}(t)}"
        r"+R_{\mathrm{шарів},j}"
        r"+\frac{1}{h_{\mathrm{зовн}}(t)}"
        r"\right]^{-1}"
    )

    st.markdown("**Формула 21.6 — трансмісійні теплові втрати**")

    st.latex(
        r"\dot Q_{\mathrm{втр}}(t)"
        r"=\sum_j U_j(t)A_j"
        r"\left[T_{\mathrm{кам}}(t)-T_{\mathrm{зовн}}(t)\right]"
    )

    st.caption(
        "Позначення: ReL — критерій Рейнольдса; NuL — критерій Нуссельта; Pr — критерій Прандтля; h — коефіцієнт тепловіддачі, Вт/(м²·К); "
        "L — характерна довжина, м; U — коефіцієнт теплопередачі, Вт/(м²·К); Rшарів — опір шарів, м²·К/Вт; Q̇втр — теплові втрати, кВт."
    )

    st.caption(
        "Для поверхневого теплообміну використовується кореляція "
        "середнього Nusselt для примусового обтікання плоскої "
        "поверхні. Для внутрішньої сторони характерна довжина — "
        "довжина основного шляху сушильного агента; для зовнішньої — "
        "найбільший габарит камери."
    )

    st.warning(
        "NASA POWER надає WS10M на висоті 10 м. У цій версії "
        "швидкість не перераховується до фактичної висоти сушарки, "
        "оскільки для такого перерахунку потрібні додаткові параметри "
        "шорсткості місцевості. Тому hзовн є розрахунковим "
        "коефіцієнтом примусової конвекції на основі WS10M. "
        "Природна конвекція та радіаційний теплообмін тут окремо "
        "не додаються."
    )

    if (
        "construction_thermal_capacity_components"
        not in st.session_state
    ):
        st.warning(
            "Немає розрахованих даних конструкції з п.20. "
            "У вкладці «15. Конструкція і теплоємність» позначте "
            "потрібні рядки «Враховувати», введіть ненульові "
            "властивості та натисніть «Зберегти дані п.20». "
            "Перевірте повідомлення про успішний РОЗРАХУНОК, "
            "а не лише натискання кнопки."
        )

    elif "coupled_drying_profile" not in st.session_state:
        st.warning(
            "Спочатку виконайте спільний розрахунок сушіння."
        )

    elif "coupled_drying_zone_profile" not in st.session_state:
        st.warning(
            "Для п.21 потрібен зональний профіль температури "
            "та вологовмісту повітря."
        )

    elif "dryer_geometry" not in st.session_state:
        st.warning(
            "Для п.21 потрібна геометрія сушильної камери."
        )

    else:
        construction21 = (
            st.session_state[
                "construction_thermal_capacity_components"
            ]
        )

        try:
            (
                envelope_layers21,
                envelope_assemblies21,
            ) = build_envelope_assemblies_stage21(
                construction21
            )

        except Exception as exc:
            st.warning(str(exc))

        else:
            st.markdown(
                "#### Шари огородження з п.20"
            )

            stage21_layers_display = (
                envelope_layers21[
                    [
                        "assembly",
                        "component",
                        "area_m2",
                        "thickness_mm",
                        "thermal_conductivity_w_m_k",
                        "layer_resistance_m2_k_w",
                        "source_note",
                    ]
                ]
                .copy()
                .rename(
                    columns={
                        "assembly": "Вузол огородження",
                        "component": "Шар / матеріал",
                        "area_m2": "A, м²",
                        "thickness_mm": "δ, мм",
                        "thermal_conductivity_w_m_k": (
                            "λ, Вт/(м·К)"
                        ),
                        "layer_resistance_m2_k_w": (
                            "Rᵢ, м²·К/Вт"
                        ),
                        "source_note": (
                            "Джерело / примітка"
                        ),
                    }
                )
            )

            st.dataframe(
                stage21_layers_display,
                width="stretch",
                hide_index=True,
            )

            st.markdown(
                "#### Опір матеріальних шарів"
            )

            stage21_assemblies_display = (
                envelope_assemblies21[
                    [
                        "assembly",
                        "area_m2",
                        "layer_count",
                        "r_layers_m2_k_w",
                    ]
                ]
                .copy()
                .rename(
                    columns={
                        "assembly": "Вузол огородження",
                        "area_m2": "A, м²",
                        "layer_count": "Кількість шарів",
                        "r_layers_m2_k_w": (
                            "Rшарів, м²·К/Вт"
                        ),
                    }
                )
            )

            st.dataframe(
                stage21_assemblies_display,
                width="stretch",
                hide_index=True,
            )

            try:
                (
                    heat_loss_profile21,
                    heat_loss_envelope21,
                    heat_loss_summary21,
                ) = calculate_transmission_heat_losses_stage21(
                    coupled_profile=st.session_state[
                        "coupled_drying_profile"
                    ],
                    zone_profile=st.session_state[
                        "coupled_drying_zone_profile"
                    ],
                    envelope_assemblies_df=(
                        envelope_assemblies21
                    ),
                    geometry=st.session_state[
                        "dryer_geometry"
                    ],
                    step_minutes=int(
                        model_step_minutes
                    ),
                )

            except Exception as exc:
                st.warning(str(exc))

            else:
                st.session_state[
                    "heat_loss_profile"
                ] = heat_loss_profile21

                st.session_state[
                    "heat_loss_envelope"
                ] = heat_loss_envelope21

                st.session_state[
                    "heat_loss_summary"
                ] = heat_loss_summary21

                st.markdown(
                    "#### Автоматично визначений поверхневий теплообмін"
                )

                a1, a2, a3, a4 = st.columns(4)

                a1.metric(
                    "Середній hвн",
                    (
                        f"{heat_loss_summary21['mean_h_inside_w_m2_k']:.3f} "
                        "Вт/(м²·К)"
                    ),
                )

                a2.metric(
                    "Середній hзовн",
                    (
                        f"{heat_loss_summary21['mean_h_outside_w_m2_k']:.3f} "
                        "Вт/(м²·К)"
                    ),
                )

                a3.metric(
                    "Lвн",
                    (
                        f"{heat_loss_summary21['inside_characteristic_length_m']:.3f} "
                        "м"
                    ),
                )

                a4.metric(
                    "Lзовн",
                    (
                        f"{heat_loss_summary21['outside_characteristic_length_m']:.3f} "
                        "м"
                    ),
                )

                st.caption(
                    "Vвн визначається як повна витрата вентилятора, "
                    "поділена на геометричний переріз камери. "
                    "Vзовн = WS10M із погодного ряду NASA POWER."
                )

                r1, r2, r3, r4 = st.columns(4)

                r1.metric(
                    "Середній Reвн",
                    (
                        f"{heat_loss_summary21['mean_re_inside']:.0f}"
                    ),
                )

                r2.metric(
                    "Середній Nuвн",
                    (
                        f"{heat_loss_summary21['mean_nu_inside']:.2f}"
                    ),
                )

                r3.metric(
                    "Середній Reзовн",
                    (
                        f"{heat_loss_summary21['mean_re_outside']:.0f}"
                    ),
                )

                r4.metric(
                    "Середній Nuзовн",
                    (
                        f"{heat_loss_summary21['mean_nu_outside']:.2f}"
                    ),
                )

                st.markdown(
                    "#### Коефіцієнт теплопередачі огородження"
                )

                stage21_u_display = (
                    heat_loss_envelope21.copy().rename(
                        columns={
                            "assembly": "Вузол огородження",
                            "area_m2": "A, м²",
                            "r_layers_m2_k_w": (
                                "Rшарів, м²·К/Вт"
                            ),
                            "mean_h_inside_w_m2_k": (
                                "hвн,сер, Вт/(м²·К)"
                            ),
                            "mean_h_outside_w_m2_k": (
                                "hзовн,сер, Вт/(м²·К)"
                            ),
                            "mean_r_inside_m2_k_w": (
                                "Rвн,сер, м²·К/Вт"
                            ),
                            "mean_r_outside_m2_k_w": (
                                "Rзовн,сер, м²·К/Вт"
                            ),
                            "mean_u_w_m2_k": (
                                "Uсер, Вт/(м²·К)"
                            ),
                            "min_u_w_m2_k": (
                                "Umin, Вт/(м²·К)"
                            ),
                            "max_u_w_m2_k": (
                                "Umax, Вт/(м²·К)"
                            ),
                        }
                    )
                )

                st.dataframe(
                    stage21_u_display,
                    width="stretch",
                    hide_index=True,
                )

                b1, b2, b3, b4 = st.columns(4)

                b1.metric(
                    "Середньозважений U",
                    (
                        f"{heat_loss_summary21['mean_area_weighted_u_w_m2_k']:.3f} "
                        "Вт/(м²·К)"
                    ),
                )

                b2.metric(
                    "Пікові теплові втрати",
                    (
                        f"{heat_loss_summary21['peak_transmission_heat_loss_kw']:.3f} "
                        "кВт"
                    ),
                )

                b3.metric(
                    "Середні теплові втрати",
                    (
                        f"{heat_loss_summary21['mean_transmission_heat_loss_kw']:.3f} "
                        "кВт"
                    ),
                )

                if pd.notna(
                    heat_loss_summary21[
                        "total_transmission_heat_loss_kwh"
                    ]
                ):
                    total_loss_text21 = (
                        f"{heat_loss_summary21['total_transmission_heat_loss_kwh']:.3f} "
                        "кВт·год"
                    )
                else:
                    total_loss_text21 = "не визначено"

                b4.metric(
                    "Енергія теплових втрат",
                    total_loss_text21,
                )

                missing21 = int(
                    heat_loss_summary21[
                        "missing_active_interval_count"
                    ]
                )

                if missing21 == 0:
                    st.success(
                        "hвн(t), hзовн(t), U(t) та теплові втрати "
                        "визначені для всіх активних інтервалів сушіння."
                    )
                else:
                    st.warning(
                        f"Для {missing21} активних інтервалів "
                        "не вдалося визначити поверхневий теплообмін. "
                        "Сумарна енергія втрат для такого ряду "
                        "не визначається за неповним набором інтервалів."
                    )

                st.markdown(
                    "#### Швидкості та коефіцієнти теплообміну"
                )

                st.write(
                    "**Внутрішня швидкість повітря**"
                )

                st.line_chart(
                    heat_loss_profile21[
                        [
                            "heat_loss_inside_bulk_velocity_m_s",
                        ]
                    ].rename(
                        columns={
                            "heat_loss_inside_bulk_velocity_m_s": (
                                "Vвн, м/с"
                            ),
                        }
                    ),
                    width="stretch",
                )

                st.write(
                    "**Зовнішня швидкість вітру NASA POWER**"
                )

                st.line_chart(
                    heat_loss_profile21[
                        [
                            "heat_loss_ws10m_m_s",
                        ]
                    ].rename(
                        columns={
                            "heat_loss_ws10m_m_s": (
                                "WS10M, м/с"
                            ),
                        }
                    ),
                    width="stretch",
                )

                st.write(
                    "**Коефіцієнти поверхневого теплообміну**"
                )

                st.line_chart(
                    heat_loss_profile21[
                        [
                            "h_inside_w_m2_k",
                            "h_outside_w_m2_k",
                        ]
                    ].rename(
                        columns={
                            "h_inside_w_m2_k": (
                                "hвн, Вт/(м²·К)"
                            ),
                            "h_outside_w_m2_k": (
                                "hзовн, Вт/(м²·К)"
                            ),
                        }
                    ),
                    width="stretch",
                )

                st.markdown(
                    "#### Температурний напір"
                )

                st.line_chart(
                    heat_loss_profile21[
                        [
                            "heat_loss_chamber_temp_c",
                            "heat_loss_ambient_temp_c",
                        ]
                    ].rename(
                        columns={
                            "heat_loss_chamber_temp_c": (
                                "Tкам, °C"
                            ),
                            "heat_loss_ambient_temp_c": (
                                "Tзовн, °C"
                            ),
                        }
                    ),
                    width="stretch",
                )

                st.markdown(
                    "#### Теплова потужність втрат"
                )

                st.line_chart(
                    heat_loss_profile21[
                        ["heat_loss_power_kw"]
                    ].rename(
                        columns={
                            "heat_loss_power_kw": (
                                "Q̇втр, кВт"
                            )
                        }
                    ),
                    width="stretch",
                )

                st.markdown(
                    "#### Накопичена теплова енергія втрат"
                )

                st.line_chart(
                    heat_loss_profile21[
                        [
                            "heat_loss_energy_kwh_cumulative"
                        ]
                    ].rename(
                        columns={
                            "heat_loss_energy_kwh_cumulative": (
                                "Qвтр,Σ, кВт·год"
                            )
                        }
                    ),
                    width="stretch",
                )

                st.download_button(
                    "Завантажити часовий ряд п.21",
                    data=dataframe_to_csv_bytes(
                        heat_loss_profile21
                    ),
                    file_name=(
                        "stage21_heat_transfer_and_losses.csv"
                    ),
                    mime="text/csv",
                    width="stretch",
                    key="download_stage21_heat_losses_v3",
                )

                st.download_button(
                    "Завантажити параметри огороджень п.21",
                    data=dataframe_to_csv_bytes(
                        heat_loss_envelope21
                    ),
                    file_name=(
                        "stage21_envelope_heat_transfer.csv"
                    ),
                    mime="text/csv",
                    width="stretch",
                    key="download_stage21_envelope_v3",
                )


# ---------------------------------------------------------------------
# 17. РЕКУПЕРАЦІЯ ТЕПЛОТИ ВІДПРАЦЬОВАНОГО СУШИЛЬНОГО АГЕНТА
# ---------------------------------------------------------------------
with tab_recuperation:
    st.subheader(
        "Етап 22. Потенціал рекуперації теплоти відпрацьованого повітря"
    )

    st.info(
        "На цьому етапі не задається довільна ефективність "
        "рекуператора. Спочатку визначається теоретично доступна "
        "відчутна теплота відпрацьованого сушильного агента та "
        "виконується параметричний аналіз для ε = 0…1."
    )

    st.markdown(
        "#### Вхідні потоки"
    )

    st.markdown("**Формула 22.1 — температура гарячого потоку на вході рекуператора**")

    st.latex(
        r"T_{\mathrm{гар,вх}}(t)"
        r"=T_{\mathrm{вих,кам}}(t)"
    )

    st.markdown("**Формула 22.2 — температура холодного потоку на вході рекуператора**")

    st.latex(
        r"T_{\mathrm{хол,вх}}(t)"
        r"=T_{\mathrm{зовн}}(t)"
    )

    st.markdown("**Формула 22.3 — теплоємнісна витрата гарячого потоку**")

    st.latex(
        r"C_{\mathrm{гар}}(t)"
        r"=\dot m_{\mathrm{с.п.}}"
        r"\left(1.006+1.86d_{\mathrm{гар}}\right)"
    )

    st.markdown("**Формула 22.4 — теплоємнісна витрата холодного потоку**")

    st.latex(
        r"C_{\mathrm{хол}}(t)"
        r"=\dot m_{\mathrm{с.п.}}"
        r"\left(1.006+1.86d_{\mathrm{хол}}\right)"
    )

    st.markdown("**Формула 22.5 — теоретично максимальна потужність рекуперації**")

    st.latex(
        r"\dot Q_{\max}(t)"
        r"=C_{\min}(t)"
        r"\max\left["
        r"T_{\mathrm{гар,вх}}(t)"
        r"-T_{\mathrm{хол,вх}}(t),0"
        r"\right]"
    )

    st.write(
        "Для конкретного рекуператора після визначення його "
        "ефективності буде:"
    )

    st.markdown("**Формула 22.6 — фактична потужність рекуперації**")

    st.latex(
        r"\dot Q_{\mathrm{рек}}(t)"
        r"=\varepsilon_{\mathrm{рек}}"
        r"\dot Q_{\max}(t)"
    )

    st.caption(
        "Позначення: Tгар,вх і Tхол,вх — температури потоків на вході, °C; Cгар і Cхол — теплоємнісні витрати, кВт/К; "
        "Cmin — менша теплоємнісна витрата; Q̇max — теоретична максимальна потужність рекуперації, кВт; εрек — ефективність; Q̇рек — повернена потужність, кВт."
    )

    st.warning(
        "Поточна постановка відповідає сухому відчутному "
        "повітря-повітря рекуператору. Якщо гарячий потік "
        "охолоджується до точки роси, проста суха модель перестає "
        "бути достатньою. Програма показує таку ситуацію лише як "
        "діагностичний ризик конденсації за температурою середнього "
        "гарячого потоку; локальна температура стінки теплообмінника "
        "поки не моделюється."
    )

    if "coupled_drying_profile" not in st.session_state:
        st.warning(
            "Спочатку виконайте спільний розрахунок сушіння."
        )

    else:
        try:
            (
                recuperation_profile22,
                recuperation_scenarios22,
                recuperation_summary22,
            ) = calculate_recuperation_potential_stage22(
                coupled_profile=st.session_state[
                    "coupled_drying_profile"
                ],
                step_minutes=int(
                    model_step_minutes
                ),
            )

        except Exception as exc:
            st.warning(str(exc))

        else:
            st.session_state[
                "recuperation_profile"
            ] = recuperation_profile22

            st.session_state[
                "recuperation_scenarios"
            ] = recuperation_scenarios22

            st.session_state[
                "recuperation_summary"
            ] = recuperation_summary22

            c1, c2, c3, c4 = st.columns(4)

            c1.metric(
                "Tгар,вх, сер",
                (
                    f"{recuperation_summary22['mean_hot_inlet_temp_c']:.2f} "
                    "°C"
                ),
            )

            c2.metric(
                "Tхол,вх, сер",
                (
                    f"{recuperation_summary22['mean_cold_inlet_temp_c']:.2f} "
                    "°C"
                ),
            )

            c3.metric(
                "Точка роси гарячого потоку",
                (
                    f"{recuperation_summary22['mean_hot_inlet_dew_point_c']:.2f} "
                    "°C"
                ),
            )

            c4.metric(
                "Пікова Q̇max",
                (
                    f"{recuperation_summary22['peak_qmax_sensible_kw']:.3f} "
                    "кВт"
                ),
            )

            c5, c6, c7 = st.columns(3)

            c5.metric(
                "Середня Q̇max",
                (
                    f"{recuperation_summary22['mean_qmax_sensible_kw']:.3f} "
                    "кВт"
                ),
            )

            c6.metric(
                "Теоретична Qmax за цикл",
                (
                    f"{recuperation_summary22['qmax_sensible_energy_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            c7.metric(
                "Макс. компенсація нагрівання повітря",
                (
                    f"{recuperation_summary22['maximum_theoretical_heating_offset_pct']:.1f} "
                    "%"
                ),
            )

            st.markdown(
                "#### Температури потоків і точка роси"
            )

            st.line_chart(
                recuperation_profile22[
                    [
                        "recup_hot_in_temp_c",
                        "recup_cold_in_temp_c",
                        "recup_hot_in_dew_point_c",
                    ]
                ].rename(
                    columns={
                        "recup_hot_in_temp_c": (
                            "Tгар,вх, °C"
                        ),
                        "recup_cold_in_temp_c": (
                            "Tхол,вх, °C"
                        ),
                        "recup_hot_in_dew_point_c": (
                            "Tdp,гар, °C"
                        ),
                    }
                ),
                width="stretch",
            )

            st.markdown(
                "#### Теоретично доступна потужність рекуперації"
            )

            st.line_chart(
                recuperation_profile22[
                    [
                        "recup_qmax_sensible_kw",
                        "recup_baseline_air_heating_kw",
                    ]
                ].rename(
                    columns={
                        "recup_qmax_sensible_kw": (
                            "Q̇max, кВт"
                        ),
                        "recup_baseline_air_heating_kw": (
                            "Q̇нагр,без рекуп., кВт"
                        ),
                    }
                ),
                width="stretch",
            )

            st.markdown(
                "#### Параметричний аналіз за ефективністю рекуператора"
            )

            scenarios_display22 = (
                recuperation_scenarios22.copy()
            )

            scenarios_display22["effectiveness"] = (
                scenarios_display22[
                    "effectiveness"
                ]
                * 100.0
            )

            scenarios_display22 = (
                scenarios_display22.rename(
                    columns={
                        "effectiveness": (
                            "εрек, %"
                        ),
                        "recovered_energy_kwh": (
                            "Qрек, кВт·год"
                        ),
                        "residual_air_heating_kwh": (
                            "Qдогр, кВт·год"
                        ),
                        "air_heating_reduction_pct": (
                            "Зменшення нагрівання, %"
                        ),
                        "mean_cold_outlet_temp_c": (
                            "Tхол,вих,сер, °C"
                        ),
                        "mean_hot_outlet_temp_c": (
                            "Tгар,вих,сер, °C"
                        ),
                        "bulk_dewpoint_risk_intervals": (
                            "Інтервали з діагн. ризиком конденсації"
                        ),
                    }
                )
            )

            st.dataframe(
                scenarios_display22,
                width="stretch",
                hide_index=True,
            )

            eps_limit22 = recuperation_summary22[
                "minimum_bulk_dewpoint_effectiveness_limit"
            ]

            if pd.notna(eps_limit22):
                st.write(
                    "Найменше значення ефективності, при якому "
                    "за поточною **діагностикою середнього гарячого "
                    "потоку** хоча б в одному активному інтервалі "
                    "його розрахункова температура на виході досягає "
                    "точки роси:"
                )

                st.metric(
                    "ε за bulk-dewpoint діагностикою",
                    f"{eps_limit22 * 100.0:.1f} %",
                )

                st.caption(
                    "Це не є допустимою паспортною межею "
                    "рекуператора і не гарантує відсутності "
                    "конденсації на стінці. Для точної перевірки "
                    "потрібні геометрія теплообмінника та локальні "
                    "температури його поверхні."
                )

            st.download_button(
                "Завантажити часовий ряд п.22",
                data=dataframe_to_csv_bytes(
                    recuperation_profile22
                ),
                file_name=(
                    "stage22_recuperation_potential.csv"
                ),
                mime="text/csv",
                width="stretch",
                key="download_stage22_profile",
            )

            st.download_button(
                "Завантажити сценарії ефективності п.22",
                data=dataframe_to_csv_bytes(
                    recuperation_scenarios22
                ),
                file_name=(
                    "stage22_recuperation_effectiveness_scenarios.csv"
                ),
                mime="text/csv",
                width="stretch",
                key="download_stage22_scenarios",
            )


# ---------------------------------------------------------------------
# 18. ЗВЕДЕНИЙ НЕСТАЦІОНАРНИЙ ТЕПЛОВИЙ БАЛАНС
# ---------------------------------------------------------------------
with tab_heat_balance:
    st.subheader(
        "Етап 23. Зведений нестаціонарний тепловий баланс"
    )

    st.info(
        "Мета п.23 — звести вже розраховані складові в одну "
        "енергетичну схему та не допустити подвійного обліку. "
        "Часові профілі нагрівання продукту та конструкцій включаються лише після їх окремого динамічного розрахунку."
    )

    st.markdown(
        "#### Динамічно замкнена частина балансу"
    )

    st.markdown("**Формула 23.1 — теплова потужність нагрівання повітря після рекуперації**")

    st.latex(
        r"\dot Q_{\mathrm{пов,після\,рек}}(t,\varepsilon)"
        r"=\max\left["
        r"\dot Q_{\mathrm{пов}}(t)"
        r"-\varepsilon_{\mathrm{рек}}\dot Q_{\max,\mathrm{рек}}(t),"
        r"0\right]"
    )

    st.markdown("**Формула 23.2 — відома динамічна теплова потреба**")

    st.latex(
        r"\dot Q_{\mathrm{відом}}(t,\varepsilon)"
        r"="
        r"\dot Q_{\mathrm{пов,після\,рек}}(t,\varepsilon)"
        r"+\dot Q_{\mathrm{втр}}(t)"
    )

    st.write(
        "Тут **не додається окремо** теплота фазового переходу "
        "з п.18. У зональній моделі п.15 зволоження повітря "
        "супроводжується його охолодженням при практично сталій "
        "ентальпії, тому повторне додавання Qвип завищило б "
        "зовнішню теплову потребу."
    )

    st.markdown("**Формула 23.3 — контроль ентальпійної узгодженості камери**")

    st.latex(
        r"h_{\mathrm{вих,кам}}(t)"
        r"\approx h_{\mathrm{вх,кам}}(t)"
    )

    st.markdown(
        "#### Що ще не можна довільно включити в часовий баланс"
    )

    st.write(
        "П.19 дає інтегральну проєктну енергію нагрівання продукту, "
        "але поки не визначає Q̇прод(t). П.20 дає теплову ємність "
        "конструкції Cконстр, але без Tконстр(t) неможливо отримати "
        "Q̇констр(t). Тому ці складові показуються окремо."
    )

    st.markdown("**Формула 23.4 — теплова потужність накопичення конструкції**")

    st.latex(
        r"\dot Q_{\mathrm{констр}}(t)"
        r"=C_{\mathrm{констр}}"
        r"\frac{dT_{\mathrm{констр}}}{dt}"
    )

    st.caption(
        "Позначення: Q̇пов,після рек — потужність нагрівання повітря після рекуперації, кВт; Q̇відом — відома частина теплової потреби, кВт; "
        "Q̇втр — трансмісійні втрати, кВт; hвх,кам і hвих,кам — ентальпії повітря на вході та виході камери; Cконстр — теплова ємність, кДж/К; Tконстр — температура конструкції, °C."
    )

    prerequisites23 = [
        "air_heating_profile",
        "heat_loss_profile",
        "recuperation_profile",
    ]

    missing23 = [
        key
        for key in prerequisites23
        if key not in st.session_state
    ]

    if missing23:
        st.warning(
            "Для п.23 спочатку мають бути сформовані п.17, п.21 "
            "і п.22. Відсутні: "
            + ", ".join(missing23)
        )

    else:
        try:
            (
                heat_balance_profile23,
                heat_balance_scenarios23,
                heat_balance_ledger23,
                heat_balance_summary23,
            ) = calculate_unified_heat_balance_stage23(
                air_heating_profile=st.session_state[
                    "air_heating_profile"
                ],
                heat_loss_profile=st.session_state[
                    "heat_loss_profile"
                ],
                recuperation_profile=st.session_state[
                    "recuperation_profile"
                ],
                product_summary=st.session_state.get(
                    "product_heating_summary"
                ),
                evaporation_summary=st.session_state.get(
                    "evaporation_energy_summary"
                ),
                construction_summary=st.session_state.get(
                    "construction_thermal_capacity_summary"
                ),
                step_minutes=int(
                    model_step_minutes
                ),
            )

        except Exception as exc:
            st.warning(str(exc))

        else:
            st.session_state[
                "heat_balance_profile"
            ] = heat_balance_profile23

            st.session_state[
                "heat_balance_scenarios"
            ] = heat_balance_scenarios23

            st.session_state[
                "heat_balance_ledger"
            ] = heat_balance_ledger23

            st.session_state[
                "heat_balance_summary"
            ] = heat_balance_summary23

            st.markdown(
                "#### Контроль узгодженості попередніх етапів"
            )

            k1, k2 = st.columns(2)

            k1.metric(
                "Макс. різниця п.17 ↔ базова потреба п.22",
                (
                    f"{heat_balance_summary23['max_stage17_stage22_baseline_error_kw']:.6f} "
                    "кВт"
                ),
            )

            k2.metric(
                "Макс. |ΔQ̇ентальпії| через камеру",
                (
                    f"{heat_balance_summary23['max_chamber_air_enthalpy_balance_error_kw']:.6f} "
                    "кВт"
                ),
            )

            st.caption(
                "Перша перевірка контролює, що п.22 використовує ту "
                "саму базову потребу нагрівання повітря, що й п.17. "
                "Друга показує, наскільки близько зональна модель п.15 "
                "дотримується сталої ентальпії сушильного агента."
            )

            st.markdown(
                "#### Енергетичний реєстр"
            )

            ledger_display23 = (
                heat_balance_ledger23.copy().rename(
                    columns={
                        "component": "Складова",
                        "role": "Роль у п.23",
                        "energy_kwh": "Енергія, кВт·год",
                        "time_resolved": "Часовий профіль",
                    }
                )
            )

            st.dataframe(
                ledger_display23,
                width="stretch",
                hide_index=True,
            )

            s1, s2, s3, s4 = st.columns(4)

            s1.metric(
                "Нагрівання повітря без рекуперації",
                (
                    f"{heat_balance_summary23['air_heating_no_rec_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            s2.metric(
                "Трансмісійні втрати",
                (
                    f"{heat_balance_summary23['transmission_loss_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            s3.metric(
                "Відомий динамічний баланс, ε=0",
                (
                    f"{heat_balance_summary23['known_dynamic_no_rec_kwh']:.3f} "
                    "кВт·год"
                ),
            )

            product23 = heat_balance_summary23[
                "product_design_heat_kwh"
            ]

            if pd.notna(product23):
                product23_text = (
                    f"{product23:.3f} кВт·год"
                )
            else:
                product23_text = "не визначено"

            s4.metric(
                "Проєктна теплота нагрівання продукту",
                product23_text,
            )

            st.markdown(
                "#### Параметричний баланс за ефективністю рекуперації"
            )

            scenario_display23 = (
                heat_balance_scenarios23.copy()
            )

            scenario_display23["effectiveness"] = (
                scenario_display23[
                    "effectiveness"
                ]
                * 100.0
            )

            scenario_display23 = (
                scenario_display23.rename(
                    columns={
                        "effectiveness": "εрек, %",
                        "recovered_sensible_energy_kwh": (
                            "Qрек, кВт·год"
                        ),
                        "fresh_air_heating_after_rec_kwh": (
                            "Qпов після рек., кВт·год"
                        ),
                        "transmission_loss_kwh": (
                            "Qвтр, кВт·год"
                        ),
                        "known_dynamic_source_energy_kwh": (
                            "Eвідом,дин, кВт·год"
                        ),
                        "product_design_heat_kwh": (
                            "Qпрод,проєкт, кВт·год"
                        ),
                        "known_cycle_energy_plus_product_kwh": (
                            "Eвідом + Qпрод, кВт·год"
                        ),
                        "construction_storage_status": (
                            "Конструкція"
                        ),
                        "source_reduction_vs_no_rec_pct": (
                            "Зменшення Eвідом, %"
                        ),
                    }
                )
            )

            st.dataframe(
                scenario_display23,
                width="stretch",
                hide_index=True,
            )

            st.caption(
                "Стовпець «Eвідом + Qпрод» ще НЕ є остаточною "
                "тепловою потребою установки, оскільки відсутній "
                "динамічний член накопичення теплоти конструкцією."
            )

            st.markdown(
                "#### Динамічна теплова потужність для трьох граничних сценаріїв"
            )

            st.caption(
                "ε = 0 %, 50 % і 100 % наведені лише для порівняння; "
                "це не вибір проєктної ефективності рекуператора."
            )

            st.line_chart(
                heat_balance_profile23[
                    [
                        "balance_known_power_eps_0_kw",
                        "balance_known_power_eps_50_kw",
                        "balance_known_power_eps_100_kw",
                    ]
                ].rename(
                    columns={
                        "balance_known_power_eps_0_kw": (
                            "Q̇відом, ε=0 %, кВт"
                        ),
                        "balance_known_power_eps_50_kw": (
                            "Q̇відом, ε=50 %, кВт"
                        ),
                        "balance_known_power_eps_100_kw": (
                            "Q̇відом, ε=100 %, кВт"
                        ),
                    }
                ),
                width="stretch",
            )

            st.markdown(
                "#### Невизначений член конструкції"
            )

            construction_capacity23 = (
                heat_balance_summary23[
                    "construction_capacity_kj_k"
                ]
            )

            if pd.notna(
                construction_capacity23
            ):
                st.metric(
                    "Cконстр",
                    (
                        f"{construction_capacity23:.2f} "
                        "кДж/К"
                    ),
                )

                st.write(
                    "Це значення вже відоме з п.20, але перетворювати "
                    "його на кВт·год без розрахованого Tконстр(t) "
                    "програма не буде."
                )

            evaporation23 = (
                heat_balance_summary23[
                    "evaporation_diagnostic_kwh"
                ]
            )

            if pd.notna(evaporation23):
                st.metric(
                    "Qвип з п.18 — лише діагностична характеристика",
                    (
                        f"{evaporation23:.3f} "
                        "кВт·год"
                    ),
                )

            st.warning(
                "Поточна сума не є остаточною тепловою потребою. Для повного нестаціонарного "
                "балансу ще потрібні температурна динаміка продукту "
                "та конструкції. Після їх введення баланс можна буде "
                "замкнути без емпіричного розподілу енергії по часу."
            )

            st.download_button(
                "Завантажити часовий ряд п.23",
                data=dataframe_to_csv_bytes(
                    heat_balance_profile23
                ),
                file_name=(
                    "stage23_unified_heat_balance_profile.csv"
                ),
                mime="text/csv",
                width="stretch",
                key="download_stage23_profile",
            )

            st.download_button(
                "Завантажити сценарії балансу п.23",
                data=dataframe_to_csv_bytes(
                    heat_balance_scenarios23
                ),
                file_name=(
                    "stage23_unified_heat_balance_scenarios.csv"
                ),
                mime="text/csv",
                width="stretch",
                key="download_stage23_scenarios",
            )


# ---------------------------------------------------------------------
# 19. ДИНАМІКА ПРОДУКТУ І КОНСТРУКЦІЇ
# ---------------------------------------------------------------------
with tab_dynamic_closure:
    st.subheader(
        "Етап 24. Динаміка температури продукту і конструкції"
    )

    st.caption(
        "Розрахунок визначає Tₚ(t), теплову інерцію багатошарового "
        "огородження та потрібну теплову потужність джерела."
    )

    prerequisites24 = [
        "coupled_drying_profile",
        "product_heating_summary",
        "construction_thermal_capacity_components",
        "heat_loss_profile",
        "air_heating_profile",
        "recuperation_profile",
        "dryer_geometry",
    ]

    missing24 = [
        key for key in prerequisites24
        if key not in st.session_state
    ]

    if missing24:
        st.warning(
            "Для розрахунку п.24 відсутні результати попередніх етапів: "
            + ", ".join(missing24)
        )

    else:
        coupled24 = st.session_state["coupled_drying_profile"]
        product_summary24 = st.session_state["product_heating_summary"]
        construction_components24 = st.session_state["construction_thermal_capacity_components"]
        heat_loss24 = st.session_state["heat_loss_profile"]
        geometry24 = st.session_state["dryer_geometry"]

        balance24 = calculate_mass_balance(
            float(initial_mass_kg),
            float(product["initial_moisture_pct"]),
            float(product["final_moisture_pct"]),
        )

        st.markdown("#### 24A. Температура продукту в нерухомому шарі")

        st.markdown("**Формула 24.1 — пористість шару**")
        st.latex(r"\varepsilon=1-\frac{\rho_{\mathrm{нас}}}{\rho_{\mathrm{з}}}")
        st.caption(
            "Позначення: ε — пористість шару, –; ρнас — насипна густина шару з геометрії моделі, кг/м³; "
            "ρз — густина окремої зернівки або скибки, кг/м³."
        )

        st.markdown("**Формула 24.2 — критерій Рейнольдса для шару**")
        st.latex(r"\mathrm{Re}_p=\frac{\rho_a u_s d_e}{\mu_a}")
        st.caption(
            "Позначення: Reₚ — критерій Рейнольдса за еквівалентним діаметром; ρa — густина повітря, кг/м³; "
            "uₛ — поверхнева швидкість повітря через шар, м/с; dₑ — еквівалентний діаметр зернівки або скибки, м; "
            "μa — динамічна в'язкість повітря, Па·с."
        )

        st.markdown("**Формула 24.3 — критерій Нуссельта для теплообміну повітря з продуктом**")
        st.latex(r"\mathrm{Nu}_p=2+1.1\,\mathrm{Re}_p^{0.6}\mathrm{Pr}^{1/3}")
        st.caption(
            "Позначення: Nuₚ — критерій Нуссельта; Pr — критерій Прандтля. "
            "Використано кореляцію Wakao–Kaguei для теплообміну між газом і частинками нерухомого шару."
        )

        st.markdown("**Формула 24.4 — коефіцієнт тепловіддачі від повітря до продукту**")
        st.latex(r"h_p=\frac{\mathrm{Nu}_p\lambda_a}{d_e}")
        st.caption("Позначення: hₚ — коефіцієнт тепловіддачі, Вт/(м²·К); λa — теплопровідність повітря, Вт/(м·К).")

        st.markdown("**Формула 24.5 — питома міжфазна поверхня шару**")
        st.latex(r"a_s=\frac{6(1-\varepsilon)}{d_e}")
        st.caption("Позначення: aₛ — площа поверхні продукту на одиницю об'єму шару, м²/м³.")

        st.markdown("**Формула 24.6 — об'ємний коефіцієнт теплообміну**")
        st.latex(r"h_v=h_p a_s")
        st.caption("Позначення: hᵥ — об'ємний коефіцієнт теплообміну, Вт/(м³·К).")

        st.markdown("**Формула 24.7 — нестаціонарний тепловий баланс продукту**")
        st.latex(
            r"C_p(t)\frac{dT_p}{dt}=h_vV_{\mathrm{ш}}\left(T_a-T_p\right)"
            r"-\dot m_{\mathrm{вип}}h_{fg}(T_p)"
        )
        st.caption(
            "Позначення: Cₚ — теплова ємність партії, кДж/К; Tₚ — температура продукту, °C; Tₐ — середня температура "
            "повітря в шарі, °C; Vш — об'єм шару, м³; ṁвип — швидкість видалення води, кг/с; "
            "hfg — питома теплота пароутворення, кДж/кг."
        )
        if MAT['key'] == 'apple':
            st.caption(f"Для скибок dₑ = 3δ = {3 * MAT['slice_mm']:.0f} мм (рівна питома поверхня), ρз = 840 кг/м³ (припущення). У спряженій моделі етапів 37–38 тепловіддачу скибок пораховано як для плоскої поверхні.")
        else:
            st.caption(
                "Літературні властивості зернівки: dₑ = 4.49 мм і ρз = 1351.4 кг/м³ — "
                "Ramaj et al. (2022), Triticum aestivum L., cv. Pionier, X = 0.123 кг/кг с.р. "
                "У тому самому джерелі наведено ρнас,ref = 782.46 кг/м³ та εref = 0.421. "
                "Референтні ρнас,ref і εref використовуються для контролю геометрії, а не замість "
                "геометрично визначених параметрів поточної моделі."
            )

        try:
            product_dynamic24, product_dynamic_summary24 = calculate_product_temperature_stage24(
                coupled_profile=coupled24,
                geometry=geometry24,
                dry_matter_kg=float(balance24["dry_matter_kg"]),
                initial_product_temp_c=float(product_summary24["initial_product_temp_c"]),
                dry_matter_cp_kj_kg_k=float(product_summary24["dry_matter_cp_kj_kg_k"]),
                water_cp_kj_kg_k=float(product_summary24["water_cp_kj_kg_k"]),
                step_minutes=int(model_step_minutes),
                equivalent_kernel_diameter_m=0.00449 if MAT['key'] == 'wheat' else 0.003 * MAT['slice_mm'],
                reference_kernel_density_kg_m3=MAT['rho'],
                max_product_temp_c=float(product.get("max_product_temp_c", product["target_drying_temp_c"])),
            )
        except Exception as exc:
            st.error(str(exc))
            product_dynamic24 = None
            product_dynamic_summary24 = None

        if product_dynamic24 is not None:
            st.session_state["stage24_product_dynamic_profile"] = product_dynamic24
            st.session_state["stage24_product_dynamic_summary"] = product_dynamic_summary24

            p1,p2,p3,p4=st.columns(4)
            p1.metric("Початкова температура Tₚ,0", f"{product_dynamic_summary24['initial_product_temp_c']:.2f} °C")
            p2.metric("Кінцева температура Tₚ,кін", f"{product_dynamic_summary24['final_product_temp_c']:.2f} °C")
            p3.metric("Максимальна температура Tₚ,max", f"{product_dynamic_summary24['max_product_temp_c_model']:.2f} °C")
            p4.metric("Чуттєва теплота продукту Qпрод,чутл", f"{product_dynamic_summary24['product_sensible_energy_kwh']:.3f} кВт·год")

            p5,p6,p7,p8=st.columns(4)
            p5.metric("Пористість шару ε", f"{product_dynamic_summary24['bed_porosity']:.3f}")
            p6.metric("Насипна густина ρнас", f"{product_dynamic_summary24['bed_bulk_density_kg_m3']:.1f} кг/м³")
            p7.metric("Середній hₚ", f"{product_dynamic_summary24['mean_product_h_w_m2_k']:.2f} Вт/(м²·К)")
            p8.metric("Середній hᵥ", f"{product_dynamic_summary24['mean_product_hv_w_m3_k']:.0f} Вт/(м³·К)")

            density_diff24 = product_dynamic_summary24["bulk_density_difference_vs_pionier_pct"]
            if MAT['key'] == 'wheat':
                st.caption(
                    "Контроль геометрії: літературне значення для Pionier "
                    "ρнас,ref = 782.46 кг/м³, εref = 0.421. "
                    f"Для поточної геометрії відхилення ρнас становить {density_diff24:+.1f} %. "
                    "Це порівняння не змінює введену геометрію автоматично."
                )

            p9,p10,p11=st.columns(3)
            p9.metric("Середній Reₚ", f"{product_dynamic_summary24['mean_product_re']:.1f}")
            p10.metric("Середній Nuₚ", f"{product_dynamic_summary24['mean_product_nu']:.2f}")
            p11.metric("Міжфазна площа Aінт", f"{product_dynamic_summary24['effective_product_surface_area_m2']:.2f} м²")

            if not product_dynamic_summary24["re_in_reference_range"]:
                st.warning("Reₚ виходить за діапазон кореляції Wakao–Kaguei 15–8500; hₚ є екстраполяцією.")
            if product_dynamic_summary24["max_product_temp_exceeded"]:
                st.error("Розрахована температура продукту перевищує встановлену допустиму межу.")

            st.markdown("**Графік 24.1 — температура продукту і сушильного агента**")
            st.line_chart(
                product_dynamic24[["stage24_product_air_mean_temp_c","stage24_product_temp_end_c"]].rename(columns={
                    "stage24_product_air_mean_temp_c":"Середня температура повітря Tₐ, °C",
                    "stage24_product_temp_end_c":"Температура продукту Tₚ, °C",
                }), width="stretch"
            )

            st.markdown("**Графік 24.2 — складові теплового балансу продукту**")
            st.line_chart(
                product_dynamic24[["stage24_product_convective_power_kw","stage24_product_latent_power_kw","stage24_product_sensible_storage_kw"]].rename(columns={
                    "stage24_product_convective_power_kw":"Теплова потужність повітря→продукт Q̇пов→прод, кВт",
                    "stage24_product_latent_power_kw":"Потужність фазового переходу Q̇вип, кВт",
                    "stage24_product_sensible_storage_kw":"Потужність нагрівання продукту Q̇прод,чутл, кВт",
                }), width="stretch"
            )
            st.caption("У баланс джерела входить Q̇прод,чутл. Q̇вип окремо не додається, оскільки фазовий перехід уже врахований у зональному ентальпійному балансі п.15.")

        st.markdown("#### 24B. Нестаціонарний тепловий баланс огородження")

        first_active24 = coupled24["active_drying_command"].fillna(False).astype(bool)
        if first_active24.any():
            first_active_index24 = first_active24[first_active24].index[0]
            default_wall_initial24 = float(pd.to_numeric(coupled24.loc[first_active_index24,"T2M"], errors="coerce"))
        else:
            default_wall_initial24 = float(pd.to_numeric(coupled24["T2M"], errors="coerce").iloc[0])

        wall_initial_mode24 = st.radio(
            "Початкова температура огородження",
            options=["Теплова рівновага із зовнішнім повітрям на початку розрахунку","Відоме значення температури"],
            index=0, key="stage24_wall_initial_mode_v2"
        )
        if wall_initial_mode24 == "Теплова рівновага із зовнішнім повітрям на початку розрахунку":
            wall_initial_temp24 = float(default_wall_initial24)
            st.caption(f"Початкова умова: Tконстр,0 = Tзовн,0 = {wall_initial_temp24:.2f} °C.")
        else:
            wall_initial_temp24 = st.number_input(
                "Початкова температура конструкції Tконстр,0, °C",
                value=float(default_wall_initial24), step=0.1, format="%.2f", key="stage24_wall_initial_temp_c_v2"
            )

        st.markdown("**Формула 24.8 — теплова ємність матеріального шару**")
        st.latex(r"C_i=m_i c_{p,i}")
        st.caption("Позначення: Cᵢ — теплова ємність шару, кДж/К; mᵢ — маса шару, кг; cₚ,ᵢ — питома теплоємність, кДж/(кг·К).")

        st.markdown("**Формула 24.9 — внутрішній термічний опір до центра першого шару**")
        st.latex(r"R_{\mathrm{вн}}=\frac{1}{h_{\mathrm{вн}}A}+\frac{\delta_1}{2\lambda_1A}")
        st.caption("Позначення: Rвн — внутрішній термічний опір, К/Вт; hвн — коефіцієнт тепловіддачі, Вт/(м²·К); A — площа, м²; δ₁ — товщина шару, м; λ₁ — теплопровідність, Вт/(м·К).")

        st.markdown("**Формула 24.10 — термічний опір між центрами сусідніх шарів**")
        st.latex(r"R_{i,i+1}=\frac{\delta_i}{2\lambda_iA}+\frac{\delta_{i+1}}{2\lambda_{i+1}A}")
        st.caption("Позначення: Rᵢ,ᵢ₊₁ — термічний опір між центрами сусідніх шарів, К/Вт.")

        st.markdown("**Формула 24.11 — зовнішній термічний опір**")
        st.latex(r"R_{\mathrm{зовн}}=\frac{\delta_n}{2\lambda_nA}+\frac{1}{h_{\mathrm{зовн}}A}")
        st.caption("Позначення: Rзовн — зовнішній термічний опір, К/Вт; hзовн — коефіцієнт тепловіддачі до зовнішнього повітря, Вт/(м²·К).")
        st.caption("Після завершення активного сушіння внутрішня поверхня приймається адіабатичною, а огородження продовжує охолоджуватися через зовнішню поверхню протягом усього 36-годинного горизонту.")

        try:
            wall_dynamic24, wall_nodes24, wall_dynamic_summary24 = simulate_multilayer_wall_stage24(
                construction_components=construction_components24,
                heat_loss_profile=heat_loss24,
                initial_construction_temp_c=float(wall_initial_temp24),
                step_minutes=int(model_step_minutes),
            )
        except Exception as exc:
            st.error(str(exc)); wall_dynamic24=None; wall_nodes24=None; wall_dynamic_summary24=None

        if wall_dynamic24 is not None:
            st.session_state["stage24_wall_dynamic_profile"] = wall_dynamic24
            st.session_state["stage24_wall_node_profile"] = wall_nodes24
            st.session_state["stage24_wall_dynamic_summary"] = wall_dynamic_summary24

            w1,w2,w3,w4=st.columns(4)
            w1.metric("Початкова Tконстр,0", f"{wall_dynamic_summary24['initial_construction_temp_c']:.2f} °C")
            w2.metric("Tконстр наприкінці сушіння", f"{wall_dynamic_summary24['wall_temp_at_end_of_active_drying_c']:.2f} °C")
            w3.metric("Tконстр наприкінці 36 год", f"{wall_dynamic_summary24['final_capacity_weighted_wall_temp_c']:.2f} °C")
            w4.metric("Пікова Q̇кам→стінка", f"{wall_dynamic_summary24['peak_chamber_to_wall_kw']:.3f} кВт")

            w5,w6,w7,w8=st.columns(4)
            w5.metric("Qкам→стінка за сушіння", f"{wall_dynamic_summary24['chamber_to_wall_energy_kwh']:.3f} кВт·год")
            w6.metric("Qстінка→зовн за сушіння", f"{wall_dynamic_summary24['wall_to_ambient_energy_kwh_active']:.3f} кВт·год")
            w7.metric("ΔUконстр за сушіння", f"{wall_dynamic_summary24['wall_storage_change_kwh_active']:.3f} кВт·год")
            w8.metric("Макс. нев'язка RC-балансу", f"{wall_dynamic_summary24['max_wall_energy_balance_residual_kw']:.6f} кВт")

            st.markdown("**Графік 24.3 — температура огородження протягом розрахункового горизонту**")
            st.line_chart(
                wall_dynamic24[["heat_loss_ambient_temp_c","stage24_wall_mean_temp_c"]].rename(columns={
                    "heat_loss_ambient_temp_c":"Зовнішня температура Tзовн, °C",
                    "stage24_wall_mean_temp_c":"Середня температура огородження Tконстр, °C",
                }), width="stretch"
            )

            st.markdown("**Графік 24.4 — потоки теплоти в огородженні**")
            st.line_chart(
                wall_dynamic24[["stage24_wall_chamber_to_wall_kw","stage24_wall_to_ambient_kw","stage24_wall_storage_kw"]].rename(columns={
                    "stage24_wall_chamber_to_wall_kw":"Потік камера→стінка Q̇кам→стінка, кВт",
                    "stage24_wall_to_ambient_kw":"Потік стінка→зовні Q̇стінка→зовн, кВт",
                    "stage24_wall_storage_kw":"Зміна внутрішньої енергії dUконстр/dt, кВт",
                }), width="stretch"
            )

        if product_dynamic24 is not None and wall_dynamic24 is not None:
            st.markdown("#### 24C. Уточнений тепловий баланс джерела")
            st.markdown("**Формула 24.12 — потрібна теплова потужність джерела**")
            st.latex(
                r"\dot Q_{\mathrm{дж}}(t)=\max\left[\dot Q_{\mathrm{пов}}(t)-\varepsilon_{\mathrm{рек}}"
                r"\dot Q_{\max,\mathrm{рек}}(t),0\right]+\dot Q_{\mathrm{прод,чутл}}(t)+\dot Q_{\mathrm{кам\to стінка}}(t)"
            )
            st.caption(
                "Позначення: Q̇дж — потрібна теплова потужність джерела, кВт; Q̇пов — потужність нагрівання свіжого повітря, кВт; "
                "εрек — ефективність рекуператора; Q̇max,рек — теоретично доступна потужність рекуперації, кВт; "
                "Q̇прод,чутл — потужність нагрівання продукту, кВт; Q̇кам→стінка — тепловий потік із камери в огородження, кВт."
            )

            try:
                corrected_profile24, corrected_scenarios24, corrected_summary24 = calculate_corrected_heat_balance_stage24(
                    air_heating_profile=st.session_state["air_heating_profile"],
                    recuperation_profile=st.session_state["recuperation_profile"],
                    product_dynamic_profile=product_dynamic24,
                    wall_dynamic_profile=wall_dynamic24,
                    step_minutes=int(model_step_minutes),
                )
            except Exception as exc:
                st.error(str(exc))
            else:
                st.session_state["stage24_corrected_heat_balance_profile"] = corrected_profile24
                st.session_state["stage24_corrected_heat_balance_scenarios"] = corrected_scenarios24
                st.session_state["stage24_corrected_heat_balance_summary"] = corrected_summary24

                b1,b2,b3,b4=st.columns(4)
                b1.metric("Чуттєва теплота продукту Qпрод,чутл", f"{corrected_summary24['product_sensible_energy_kwh']:.3f} кВт·год")
                b2.metric("Теплота в огородження Qкам→стінка", f"{corrected_summary24['dynamic_wall_load_energy_kwh']:.3f} кВт·год")
                b3.metric("Енергія джерела Eдж при εрек=0 %", f"{corrected_summary24['corrected_source_no_rec_kwh']:.3f} кВт·год")
                b4.metric("Енергія джерела Eдж при εрек=50 %", f"{corrected_summary24['corrected_source_eps50_kwh']:.3f} кВт·год")

                scenarios_display24=corrected_scenarios24.copy()
                scenarios_display24["effectiveness"]*=100.0
                scenarios_display24=scenarios_display24.rename(columns={
                    "effectiveness":"Ефективність рекуператора εрек, %",
                    "air_after_rec_kwh":"Нагрівання повітря після рекуперації Qпов, кВт·год",
                    "product_sensible_kwh":"Нагрівання продукту Qпрод,чутл, кВт·год",
                    "dynamic_wall_load_kwh":"Теплота в огородження Qкам→стінка, кВт·год",
                    "corrected_source_energy_kwh":"Потрібна енергія джерела Eдж, кВт·год",
                    "peak_corrected_source_kw":"Пікова потужність джерела Q̇дж,max, кВт",
                })
                st.dataframe(scenarios_display24,width="stretch",hide_index=True)

                st.markdown("**Графік 24.5 — потрібна теплова потужність джерела**")
                st.line_chart(
                    corrected_profile24[["stage24_corrected_source_eps_0_kw","stage24_corrected_source_eps_50_kw","stage24_corrected_source_eps_100_kw"]].rename(columns={
                        "stage24_corrected_source_eps_0_kw":"Q̇дж при εрек=0 %, кВт",
                        "stage24_corrected_source_eps_50_kw":"Q̇дж при εрек=50 %, кВт",
                        "stage24_corrected_source_eps_100_kw":"Q̇дж при εрек=100 %, кВт",
                    }), width="stretch"
                )
                st.caption(
                    "Поточна теплова модель є one-way: Tₚ(t) уточнює тепловий баланс, але кінетика п.15 у цьому самому запуску повторно не перераховується."
                )

                st.download_button(
                    "Завантажити часовий ряд п.24", data=dataframe_to_csv_bytes(corrected_profile24),
                    file_name="stage24_product_wall_dynamic_balance.csv", mime="text/csv", width="stretch", key="download_stage24_profile_v2"
                )
                st.download_button(
                    "Завантажити сценарії п.24", data=dataframe_to_csv_bytes(corrected_scenarios24),
                    file_name="stage24_corrected_heat_balance_scenarios.csv", mime="text/csv", width="stretch", key="download_stage24_scenarios_v2"
                )


# ---------------------------------------------------------------------
# 20. ВОДЯНИЙ СОНЯЧНИЙ КОЛЕКТОР
# ---------------------------------------------------------------------
with tab_solar_collector:
    st.subheader(
        "Етап 25. Часовий профіль корисної теплової потужності водяного сонячного колектора"
    )

    st.caption(
        "Етап складається з двох частин: "
        "перерахунку сонячної опроміненості на похилу площину колектора "
        "та розрахунку його корисної теплової потужності за паспортною "
        "характеристикою ефективності."
    )

    if "weather_model" not in st.session_state:
        st.warning(
            "Спочатку сформуйте погодний часовий ряд NASA POWER у вкладці 3."
        )

    else:
        weather25 = st.session_state[
            "weather_model"
        ].copy()

        st.markdown(
            "#### 25A. Сонячна опроміненість у площині колектора"
        )

        st.markdown(
            "**Формула 25.1 — зенітний кут Сонця**"
        )

        st.latex(
            r"\cos\theta_z="
            r"\sin\varphi\sin\delta_s"
            r"+\cos\varphi\cos\delta_s\cos\omega"
        )

        st.caption(
            "Позначення: θz — зенітний кут Сонця, град; "
            "φ — географічна широта, град; "
            "δs — сонячне схилення, град; "
            "ω — годинний кут Сонця, град. "
            "Джерело: NOAA, General Solar Position Calculations."
        )

        st.markdown(
            "**Формула 25.2 — кут падіння прямого сонячного випромінювання на колектор**"
        )

        st.latex(
            r"\cos\theta="
            r"\cos\theta_z\cos\beta"
            r"+\sin\theta_z\sin\beta"
            r"\cos(\gamma_s-\gamma_c)"
        )

        st.caption(
            "Позначення: θ — кут падіння на площину колектора, град; "
            "β — кут нахилу колектора до горизонту, град; "
            "γs — азимут Сонця, град; γc — азимут колектора, град. "
            "Азимути відлічуються від півночі за годинниковою стрілкою."
        )

        st.markdown(
            "**Формула 25.3 — пряма складова опроміненості на похилій площині**"
        )

        st.latex(
            r"G_{b,\mathrm{POA}}="
            r"DNI\max(\cos\theta,0)"
        )

        st.markdown(
            "**Формула 25.4 — розсіяна складова за ізотропною моделлю небосхилу**"
        )

        st.latex(
            r"G_{d,\mathrm{POA}}="
            r"DHI\frac{1+\cos\beta}{2}"
        )

        st.caption(
            "Джерело: ізотропна модель небосхилу, "
            "PV Performance Modeling Collaborative / Sandia."
        )

        st.markdown(
            "**Формула 25.5 — відбита від земної поверхні складова**"
        )

        st.latex(
            r"G_{g,\mathrm{POA}}="
            r"GHI\,\rho_g"
            r"\frac{1-\cos\beta}{2}"
        )

        st.caption(
            "Позначення: ρg — альбедо земної поверхні, –. "
            "Джерело: PV Performance Modeling Collaborative / Sandia."
        )

        st.markdown(
            "**Формула 25.6 — сумарна опроміненість у площині колектора**"
        )

        st.latex(
            r"G_{\mathrm{POA}}="
            r"G_{b,\mathrm{POA}}"
            r"+G_{d,\mathrm{POA}}"
            r"+G_{g,\mathrm{POA}}"
        )

        st.markdown(
            "#### Вихідні параметри колектора"
        )

        st.caption(
            "Таблицю вже заповнено пропозицією; її можна змінити. "
            "Параметри вводяться один раз і застосовуються після натискання "
            "кнопки «Зберегти параметри п.25». "
            "η₀, a₁ та a₂ потрібно брати з паспорта або сертифіката "
            "конкретного колектора для тієї самої базової площі, "
            "що використовується в розрахунку. Дробові числа в таблиці вводяться із комою (браузер українською); із крапкою залишиться попереднє значення."
        )

        default_collector25 = pd.DataFrame(
            [
                {
                    "tilt_deg": 40.0,
                    "azimuth_deg": 180.0,
                    "ground_albedo": 0.2,
                    "gross_area_m2": 8.24 if MAT['key'] == 'wheat' else 4.12,
                    "eta0": 0.753,
                    "a1_w_m2_k": 3.17,
                    "a2_w_m2_k2": 0.012,
                    "reference_inlet_temp_c": 50.0,
                    "fluid_rise_k": 10.0,
                    "source_note": f"Пропозиція: {4 if MAT['key'] == 'wheat' else 2} × Hewalex KS 2100F TP AC, Solar Keymark 011-7S2822 F; β, γc, ρg, Ti,ref — припущення",
                }
            ]
        )

        collector_form_source25 = st.session_state.get(
            "stage25_saved_collector_inputs",
            default_collector25,
        )

        with st.form(
            "stage25_collector_input_form",
            clear_on_submit=False,
        ):
            collector_editor25 = st.data_editor(
                collector_form_source25,
                hide_index=True,
                width="stretch",
                key="stage25_collector_editor",
                column_config={
                    "tilt_deg": st.column_config.NumberColumn(
                        "β, °",
                        min_value=0.0,
                        max_value=90.0,
                        step=0.1,
                        format="%.1f",
                        help="Кут нахилу колектора до горизонту.",
                    ),
                    "azimuth_deg": st.column_config.NumberColumn(
                        "γc, °",
                        min_value=0.0,
                        max_value=360.0,
                        step=1.0,
                        format="%.1f",
                        help="0° — північ, 90° — схід, 180° — південь.",
                    ),
                    "ground_albedo": st.column_config.NumberColumn(
                        "ρg, –",
                        min_value=0.0,
                        max_value=1.0,
                        step=0.01,
                        format="%.2f",
                    ),
                    "gross_area_m2": st.column_config.NumberColumn(
                        "Ag, м²",
                        min_value=0.0,
                        step=0.01,
                        format="%.3f",
                        help="Сумарна брутто-площа колекторів. Може залишатися порожньою для питомого розрахунку.",
                    ),
                    "eta0": st.column_config.NumberColumn(
                        "η₀, –",
                        min_value=0.0,
                        max_value=1.0,
                        step=0.001,
                        format="%.3f",
                    ),
                    "a1_w_m2_k": st.column_config.NumberColumn(
                        "a₁, Вт/(м²·К)",
                        min_value=0.0,
                        step=0.001,
                        format="%.3f",
                    ),
                    "a2_w_m2_k2": st.column_config.NumberColumn(
                        "a₂, Вт/(м²·К²)",
                        min_value=0.0,
                        step=0.0001,
                        format="%.4f",
                    ),
                    "reference_inlet_temp_c": st.column_config.NumberColumn(
                        "Ti,ref, °C",
                        step=0.1,
                        format="%.2f",
                        help=(
                            "Розрахункова температура теплоносія на вході. "
                            "На етапі 29 її буде замінено на Ti(t), пов’язану з температурою бака."
                        ),
                    ),
                    "fluid_rise_k": st.column_config.NumberColumn(
                        "ΔTcol, К (припущення)",
                        min_value=0.0,
                        step=0.5,
                        format="%.1f",
                        help=(
                            "Підігрів теплоносія в колекторі, To − Ti. "
                            "10 К — сценарне припущення, а не паспортне значення; "
                            "уточнити за витратою теплоносія."
                        ),
                    ),
                    "source_note": st.column_config.TextColumn(
                        "Джерело / примітка",
                    ),
                },
            )

            collector_submit25 = st.form_submit_button(
                "Зберегти параметри п.25",
                type="primary",
                use_container_width=True,
            )

        if collector_submit25:
            st.session_state[
                "stage25_saved_collector_inputs"
            ] = collector_editor25.copy()

            st.success(
                "Параметри п.25 збережено."
            )

        if "stage25_saved_collector_inputs" in st.session_state:
            collector_inputs25 = (
                st.session_state[
                    "stage25_saved_collector_inputs"
                ]
                .iloc[0]
            )

            def _num25(name):
                value = pd.to_numeric(
                    pd.Series(
                        [
                            collector_inputs25[
                                name
                            ]
                        ]
                    ),
                    errors="coerce",
                ).iloc[0]

                return (
                    None
                    if pd.isna(value)
                    else float(value)
                )

            tilt25 = _num25(
                "tilt_deg"
            )

            azimuth25 = _num25(
                "azimuth_deg"
            )

            albedo25 = _num25(
                "ground_albedo"
            )

            area25 = _num25(
                "gross_area_m2"
            )

            eta025 = _num25(
                "eta0"
            )

            a1_25 = _num25(
                "a1_w_m2_k"
            )

            a2_25 = _num25(
                "a2_w_m2_k2"
            )

            t_in_ref25 = _num25(
                "reference_inlet_temp_c"
            )

            fluid_rise25 = _num25(
                "fluid_rise_k"
            )

            geometry_ready25 = all(
                value is not None
                for value in [
                    tilt25,
                    azimuth25,
                    albedo25,
                ]
            )

            performance_ready25 = all(
                value is not None
                for value in [
                    eta025,
                    a1_25,
                    a2_25,
                    t_in_ref25,
                    fluid_rise25,
                ]
            )

            if not geometry_ready25:
                st.info(
                    "Для перерахунку сонячного випромінювання потрібно "
                    "заповнити β, γc та ρg."
                )

            else:
                try:
                    collector_resource25 = (
                        calculate_collector_plane_irradiance_stage25(
                            weather_df=weather25,
                            latitude_deg=float(
                                latitude
                            ),
                            longitude_deg=float(
                                longitude
                            ),
                            tilt_deg=float(
                                tilt25
                            ),
                            surface_azimuth_deg=float(
                                azimuth25
                            ),
                            ground_albedo=float(
                                albedo25
                            ),
                        )
                    )

                except Exception as exc:
                    st.error(
                        str(exc)
                    )

                else:
                    st.session_state[
                        "stage25_collector_resource_profile"
                    ] = collector_resource25

                    dt_h25 = (
                        float(
                            model_step_minutes
                        )
                        / 60.0
                    )

                    poa_energy25 = float(
                        (
                            collector_resource25[
                                "collector_poa_global_w_m2"
                            ]
                            / 1000.0
                            * dt_h25
                        ).sum()
                    )

                    ghi_energy25 = float(
                        (
                            pd.to_numeric(
                                collector_resource25[
                                    "ALLSKY_SFC_SW_DWN"
                                ],
                                errors="coerce",
                            )
                            .fillna(0.0)
                            / 1000.0
                            * dt_h25
                        ).sum()
                    )

                    r1, r2, r3, r4 = st.columns(4)

                    r1.metric(
                        "GHI за 36 год",
                        f"{ghi_energy25:.3f} кВт·год/м²",
                    )

                    r2.metric(
                        "GPOA за 36 год",
                        f"{poa_energy25:.3f} кВт·год/м²",
                    )

                    r3.metric(
                        "Максимальна GPOA",
                        (
                            f"{collector_resource25['collector_poa_global_w_m2'].max():.1f} "
                            "Вт/м²"
                        ),
                    )

                    r4.metric(
                        "Кут нахилу β",
                        f"{tilt25:.1f}°",
                    )

                    st.markdown(
                        "**Графік 25.1 — складові сонячної опроміненості на площині колектора**"
                    )

                    st.line_chart(
                        collector_resource25[
                            [
                                "collector_poa_beam_w_m2",
                                "collector_poa_sky_diffuse_w_m2",
                                "collector_poa_ground_w_m2",
                                "collector_poa_global_w_m2",
                            ]
                        ].rename(
                            columns={
                                "collector_poa_beam_w_m2": (
                                    "Пряма Gb,POA, Вт/м²"
                                ),
                                "collector_poa_sky_diffuse_w_m2": (
                                    "Розсіяна Gd,POA, Вт/м²"
                                ),
                                "collector_poa_ground_w_m2": (
                                    "Відбита Gg,POA, Вт/м²"
                                ),
                                "collector_poa_global_w_m2": (
                                    "Сумарна GPOA, Вт/м²"
                                ),
                            }
                        ),
                        width="stretch",
                    )

                    st.markdown(
                        "#### 25B. Корисна теплова потужність колектора"
                    )

                    st.markdown(
                        "**Формула 25.7 — квадратична характеристика теплової ефективності колектора**"
                    )

                    st.latex(
                        r"\eta_{\mathrm{th}}="
                        r"\eta_0"
                        r"-a_1\frac{T_m-T_a}{G_{\mathrm{POA}}}"
                        r"-a_2\frac{(T_m-T_a)^2}{G_{\mathrm{POA}}},"
                        r"\quad T_m=T_i+\frac{\Delta T_{col}}{2}"
                    )

                    st.markdown(
                        "**Формула 25.8 — питома корисна теплова потужність**"
                    )

                    st.latex(
                        r"\dot q_u="
                        r"\max\left["
                        r"\eta_0G_{\mathrm{POA}}"
                        r"-a_1(T_m-T_a)"
                        r"-a_2(T_m-T_a)^2,"
                        r"0\right]"
                    )

                    st.caption(
                        "Позначення: ηth — миттєва теплова ефективність; "
                        "η₀ — ефективність за нульової різниці температур; "
                        "a₁ — лінійний коефіцієнт теплових втрат, Вт/(м²·К); "
                        "a₂ — квадратичний коефіцієнт, Вт/(м²·К²); "
                        "Tm — середня температура теплоносія в колекторі, °C; "
                        "Ti — температура теплоносія на вході, °C; "
                        "ΔTcol — підігрів теплоносія в колекторі, К (припущення); "
                        "Ta — температура зовнішнього повітря, °C; "
                        "GPOA — сумарна опроміненість у площині колектора, Вт/м². "
                        "Джерело: ISO 9806 / SRCC OG-100, спрощена квадратична характеристика."
                    )

                    if not performance_ready25:
                        st.info(
                            "Профіль GPOA вже розраховано. "
                            "Для визначення корисної теплової потужності "
                            "потрібно додатково заповнити η₀, a₁, a₂, Ti,ref та ΔTcol."
                        )

                    else:
                        try:
                            (
                                collector_profile25,
                                collector_summary25,
                            ) = calculate_collector_useful_power_stage25(
                                collector_resource_df=(
                                    collector_resource25
                                ),
                                eta0=float(
                                    eta025
                                ),
                                a1_w_m2_k=float(
                                    a1_25
                                ),
                                a2_w_m2_k2=float(
                                    a2_25
                                ),
                                inlet_fluid_temperature_c=float(
                                    t_in_ref25
                                ),
                                collector_area_m2=(
                                    area25
                                ),
                                fluid_rise_k=float(
                                    fluid_rise25
                                ),
                            )

                        except Exception as exc:
                            st.error(
                                str(exc)
                            )

                        else:
                            st.session_state[
                                "stage25_collector_profile"
                            ] = collector_profile25

                            st.session_state[
                                "stage25_collector_summary"
                            ] = collector_summary25

                            st.session_state[
                                "stage25_collector_parameters"
                            ] = {
                                "tilt_deg": tilt25,
                                "azimuth_deg": azimuth25,
                                "ground_albedo": albedo25,
                                "gross_area_m2": area25,
                                "eta0": eta025,
                                "a1_w_m2_k": a1_25,
                                "a2_w_m2_k2": a2_25,
                                "reference_inlet_temp_c": (
                                    t_in_ref25
                                ),
                                "fluid_rise_k": fluid_rise25,
                            }

                            c1, c2, c3, c4 = st.columns(4)

                            c1.metric(
                                "Ti,ref",
                                f"{t_in_ref25:.2f} °C",
                            )

                            c2.metric(
                                "Макс. q̇u",
                                (
                                    f"{collector_summary25['peak_specific_power_kw_m2']:.3f} "
                                    "кВт/м²"
                                ),
                            )

                            c3.metric(
                                "qu за 36 год",
                                (
                                    f"{collector_summary25['total_specific_energy_kwh_m2']:.3f} "
                                    "кВт·год/м²"
                                ),
                            )

                            if pd.notna(
                                collector_summary25[
                                    "total_useful_energy_kwh"
                                ]
                            ):
                                c4.metric(
                                    "Qu за 36 год",
                                    (
                                        f"{collector_summary25['total_useful_energy_kwh']:.3f} "
                                        "кВт·год"
                                    ),
                                )
                            else:
                                c4.metric(
                                    "Qu за 36 год",
                                    "потрібна Ag",
                                )

                            st.markdown(
                                "**Графік 25.2 — питома корисна теплова потужність колектора**"
                            )

                            st.line_chart(
                                collector_profile25[
                                    [
                                        "collector_poa_global_w_m2",
                                        "collector_useful_specific_kw_m2",
                                    ]
                                ].rename(
                                    columns={
                                        "collector_poa_global_w_m2": (
                                            "GPOA, Вт/м²"
                                        ),
                                        "collector_useful_specific_kw_m2": (
                                            "q̇u, кВт/м²"
                                        ),
                                    }
                                ),
                                width="stretch",
                            )

                            if (
                                area25 is not None
                                and area25 > 0
                            ):
                                st.markdown(
                                    "**Графік 25.3 — корисна теплова потужність заданої площі колектора**"
                                )

                                st.line_chart(
                                    collector_profile25[
                                        [
                                            "collector_useful_power_kw",
                                        ]
                                    ].rename(
                                        columns={
                                            "collector_useful_power_kw": (
                                                "Корисна теплова потужність Q̇u, кВт"
                                            ),
                                        }
                                    ),
                                    width="stretch",
                                )

                            st.warning(
                                "Ti,ref використовується лише як розрахунковий "
                                "сценарій етапу 25. На етапі 29 температура "
                                "теплоносія на вході Ti(t) повинна надходити "
                                "з нестаціонарної моделі теплового акумулятора. "
                                "Поправка IAM на кут падіння поки не враховується, "
                                "оскільки потрібна паспортна IAM-характеристика "
                                "конкретного колектора."
                            )

                            st.download_button(
                                "Завантажити часовий ряд п.25",
                                data=dataframe_to_csv_bytes(
                                    collector_profile25
                                ),
                                file_name=(
                                    "stage25_solar_collector_profile.csv"
                                ),
                                mime="text/csv",
                                width="stretch",
                                key="download_stage25_collector_profile",
                            )

                    st.download_button(
                        "Завантажити сонячний ресурс у площині колектора",
                        data=dataframe_to_csv_bytes(
                            collector_resource25
                        ),
                        file_name=(
                            "stage25_collector_plane_irradiance.csv"
                        ),
                        mime="text/csv",
                        width="stretch",
                        key="download_stage25_poa",
                    )




# ---------------------------------------------------------------------
# 21. ЕТАП 26 — ПОТРЕБА ТЕПЛОТИ І ПОПЕРЕДНІЙ ЗАРЯД
# ---------------------------------------------------------------------
with tab_storage_load:
    st.subheader('Етап 26. Повний часовий профіль теплової потреби й попередній заряд')
    st.caption('Етап 24 задає теплове навантаження активного сушіння. Для нічного режиму '
               'додатково оцінюємо теплопередачу через огородження і втрати з повітрообміном '
               'за заданим температурним захистом від конденсації. '
               'Попередній заряд моделюється лише за фактичними погодними даними попередніх діб NASA POWER.')
    st.latex(r'\dot Q_{N}=\max(0,UA_{ch}(T_{N,set}-T_a))/1000+'
             r'\dot m_{da,N}c_{p,da}\max(0,T_{N,set}-T_a)')
    st.latex(r'T_{N,set}=\max[T_{N,min},T_{dp,a}+\Delta T_{dp,ch}'
             r'+\Delta T_{margin}+\Delta T_{surface}]')
    st.warning('Температура точки роси **в камері** зараз не вимірюється. '
               'У моделі застосовується сценарна оцінка за NASA T2MDEW, '
               'тому вона НЕ є підтвердженням запобігання конденсації. '
               'Нічна кінетика сушіння поки не розраховується.')
    old26 = st.session_state.get('stage26_load_settings',{})
    with st.form('stage26_new_load_form'):
        x1,x2,x3=st.columns(3)
        with x1:
            rec_options={'0 %':0.0,'50 %':0.5,'100 % — теоретична межа':1.0}
            old_rec = float(old26.get('recup', 0.5))
            sel_rec=st.selectbox('Рекуперація з п.24',list(rec_options),
                index=list(rec_options.values()).index(old_rec))
            night_mode=st.selectbox('Нічна програма',
                ['Захист від конденсації','Без нічного теплопідтримання'],
                index=0 if old26.get('night_mode','Захист від конденсації')=='Захист від конденсації' else 1)
            precharge_days=st.number_input('Діб попереднього заряду (NASA)',min_value=0,max_value=7,
                value=int(old26.get('precharge_days',1)),step=1)
        with x2:
            dew_extra=st.number_input('Поправка Tdp камери до Tdp NASA, К',min_value=0.0,
                value=float(old26.get('dew_extra',3.0)),step=0.5)
            margin=st.number_input('Запас над точкою роси, К',min_value=0.0,
                value=float(old26.get('margin',2.0)),step=0.5)
            surface_offset=st.number_input('Поправка Tповерхні нижча за Tповітря, К',
                min_value=0.0,value=float(old26.get('surface_offset',3.0)),step=0.5)
        with x3:
            min_temp=st.number_input('Мінімальна нічна T повітря камери, °C',
                value=float(old26.get('min_temp',20.0)),step=1.0)
            air_changes=st.number_input('Нічний повітрообмін, 1/год (сценарій)',
                min_value=0.0,value=float(old26.get('air_changes',0.1)),step=0.1)
        with st.expander('Нічна тепловіддача огородження — сценарні припущення'):
            hcol1,hcol2=st.columns(2)
            with hcol1:
                night_h_inside=st.number_input(
                    'h внутрішній, природна конвекція, Вт/(м²·К)',
                    min_value=0.1,value=float(old26.get('night_h_inside',2.5)),step=0.1)
            with hcol2:
                night_h_outside_min=st.number_input(
                    'Мінімальний h зовнішній за штилю, Вт/(м²·К)',
                    min_value=0.1,value=float(old26.get('night_h_outside_min',5.0)),step=0.1)
            st.caption('П.21 містить UA лише для активного сушіння. Уночі UA ' 
                       'обчислюється з конструкції огородження та h природної конвекції. '
                       'Ці два h — сценарні оцінки; до валідації потрібно '
                       'уточнити геометрію, орієнтацію поверхонь і променеві втрати.')
        submit26=st.form_submit_button('Обчислити етап 26 і перевірити передзаряд',type='primary',
            use_container_width=True)
    required26 = ['stage24_corrected_heat_balance_profile','stage25_collector_resource_profile',
        'stage25_collector_parameters','heat_loss_profile','heat_loss_envelope','dryer_geometry']
    miss26=[k for k in required26 if k not in st.session_state]
    if miss26:
        st.info('Для етапу 26 завершити попередні етапи. Відсутні: '+', '.join(miss26))
    else:
        current_source_hash26=stage26_upstream_fingerprint(
            st.session_state,float(latitude),float(longitude),int(model_step_minutes))
        if (not submit26 and 'stage26_load_profile' in st.session_state and
            st.session_state.get('stage26_source_hash')!=current_source_hash26):
            for key in ('stage26_load_profile','stage26_precharge_profile','stage26_load_summary',
                'stage28_sizing_table','stage28_sizing_summary','stage28_recommended_profile',
                'stage29_verified_profile','stage29_verified_summary'):
                st.session_state.pop(key,None)
            st.warning('Змінено п.21, 24, 25, геометрію або часові налаштування. '
                       'Результати п.26–29 скинуто, потрібен новий розрахунок.')
    if submit26 and not miss26:
        opts={'recup':rec_options[sel_rec], 'night_mode':night_mode,
              'precharge_days':int(precharge_days),'dew_extra':float(dew_extra),
              'margin':float(margin),'surface_offset':float(surface_offset),
              'min_temp':float(min_temp),'air_changes':float(air_changes),
              'night_h_inside':float(night_h_inside),
              'night_h_outside_min':float(night_h_outside_min)}
        try:
            process26, summ26 = stage26_prepare_load_profile(
                st.session_state['stage24_corrected_heat_balance_profile'],
                st.session_state['stage25_collector_resource_profile'],
                st.session_state['heat_loss_profile'],st.session_state['dryer_geometry'],
                opts['recup'],opts['night_mode'],opts['dew_extra'],opts['margin'],
                opts['surface_offset'],opts['min_temp'],opts['air_changes'],
                envelope_assemblies=st.session_state['heat_loss_envelope'],
                night_h_inside_w_m2_k=opts['night_h_inside'],
                night_h_outside_min_w_m2_k=opts['night_h_outside_min'])
            before26=stage26_build_precharge_profile(
                process_start=process26.index[0],precharge_days=opts['precharge_days'],
                latitude=float(latitude),longitude=float(longitude),
                step_minutes=int(model_step_minutes),
                collector_params=st.session_state['stage25_collector_parameters'])
        except Exception as err26:
            st.error('Не вдалося сформувати п.26: '+str(err26))
            for k in ('stage26_load_profile','stage26_precharge_profile','stage26_load_summary'):
                st.session_state.pop(k,None)
        else:
            st.session_state['stage26_source_hash']=current_source_hash26
            st.session_state['stage26_load_settings']=opts
            st.session_state['stage26_load_profile']=process26
            st.session_state['stage26_precharge_profile']=before26
            st.session_state['stage26_load_summary']=summ26
            for k in ('stage28_sizing_table','stage28_sizing_summary','stage28_recommended_profile',
                      'stage29_verified_profile','stage29_verified_summary'):
                st.session_state.pop(k,None)
            st.success('Профіль навантаження сформовано; попередній заряд завантажено окремо.')
    if 'stage26_load_profile' in st.session_state:
        p26=st.session_state['stage26_load_profile']; s26=st.session_state['stage26_load_summary']
        c1,c2,c3,c4=st.columns(4)
        c1.metric('Денний цикл',f"{s26['day_heat_kwh']:.2f} кВт·год")
        c2.metric('Нічне теплопідтримання',f"{s26['night_heat_kwh']:.2f} кВт·год")
        c3.metric('Загальна теплова потреба',f"{s26['total_heat_kwh']:.2f} кВт·год")
        c4.metric('Пікова потреба',f"{s26['peak_heat_kw']:.2f} кВт")
        if s26['night_hours'] > 0 and s26['night_heat_kwh'] > 0:
            st.caption(f"Розрахунковий нічний UA: {s26['night_mean_ua_w_k']:.2f} Вт/К. "
                       'Це сценарна оцінка, а не результат вимірювань.')
        st.line_chart(p26[['required_drying_kw','night_maintenance_kw','thermal_demand_kw']].rename(
            columns={'required_drying_kw':'Сушіння, кВт',
                     'night_maintenance_kw':'Нічний захист, кВт',
                     'thermal_demand_kw':'Разом, кВт'}))
        pre26=st.session_state['stage26_precharge_profile']
        st.caption(f'Наявно попереднього погодного профілю: {len(pre26)*int(model_step_minutes)/60:.0f} год. '
                   'Нуль діб означає холодний старт із температури довкілля на початку сушіння.')
        st.download_button('CSV: теплова потреба п.26',data=dataframe_to_csv_bytes(p26),
            file_name='stage26_full_heat_demand.csv',mime='text/csv')

# ---------------------------------------------------------------------
# 22. ЕТАП 27 — МАТЕРІАЛ PCM І КОНСТРУКТИВНІ ОБМЕЖЕННЯ
# ---------------------------------------------------------------------
with tab_storage_material:
    st.subheader('Етап 27. Вибір PCM, температурних меж і конструктивних параметрів')
    st.caption('Задаються ТІЛЬКИ теплофізичні властивості вибраного матеріалу та проєктні '
               'обмеження. Об’єм води, маса PCM, UA бака і UA вода–PCM НЕ вводяться: '
               'вони обчислюються на етапі 28 для кожного кандидата.')
    st.latex(r'T_{cut}=T_{dry}+\Delta T_{HX,min},\quad '
             r'E_{w}=\frac{\rho_wV_wc_w(T_{max}-T_{cut})}{3600}')
    st.latex(r'E_{pcm}=\frac{m_{pcm}\,[h(T_{max})-h(T_{cut})]}{3600}')
    default27={
       'water_density_kg_m3':997.0,'water_cp_kj_kg_k':4.186,
       'pcm_density_kg_m3':850.0,'pcm_cp_solid_kj_kg_k':2.0,
       'pcm_cp_liquid_kj_kg_k':2.2,'pcm_latent_kj_kg':180.0,
       'pcm_solidus_c':50.0,'pcm_liquidus_c':56.0,
       'pcm_conductivity_w_m_k':0.25,'pcm_plate_thickness_m':0.025,
       'pcm_water_h_w_m2_k':100.0,'pcm_packing_fraction':0.80,
       'insulation_conductivity_w_m_k':0.037,'insulation_thickness_m':0.05,
       'tank_aspect_h_d':1.5,'water_h_w_m2_k':100.0,'outside_h_w_m2_k':8.0,
       'tank_freeboard_fraction':0.10,'extra_piping_ua_w_k':0.0,
       'hx_min_approach_k':5.0,'hx_design_approach_k':10.0,'tank_max_c':75.0,
       'collector_loop_eff':0.90,'collector_inlet_offset_k':2.0,
       'collector_on_w_m2':40.0,'water_volume_min_m3':0.04,
       'tank_volume_limit_m3':8.0,'acceptable_unmet_fraction':0.001,
       'pcm_reference':'Умовний PCM (тільки сценарій, не паспорт)',
    }
    # T сушіння — лише з даних продукту, як у п.13 та п.17 (без повторного введення).
    t_dry=float(product['target_drying_temp_c'])
    saved_cfg27=st.session_state.get('stage27_design_cfg')
    if saved_cfg27 is not None and float(saved_cfg27['drying_air_c'])!=t_dry:
        for k in ('stage27_design_cfg','stage28_sizing_table','stage28_sizing_summary',
                  'stage28_recommended_profile','stage29_verified_profile','stage29_verified_summary'):
            st.session_state.pop(k,None)
        st.warning('Змінено T сушіння продукту. Результати п.27–29 скинуто: '
                   'перевір і збережи п.27 знову.')
    old27=dict(default27);old27.update(saved_cfg27 or {})
    with st.form('stage27_material_form'):
        st.markdown('**А. Властивості води та PCM**')
        x,y,z=st.columns(3)
        with x:
            rho_w=st.number_input('Густина води, кг/м³',min_value=1.0,value=float(old27['water_density_kg_m3']))
            cp_w=st.number_input('c води, кДж/(кг·К)',min_value=.01,value=float(old27['water_cp_kj_kg_k']),format='%.3f')
            rho_pcm=st.number_input('Густина PCM, кг/м³',min_value=1.0,value=float(old27['pcm_density_kg_m3']))
            pcm_ref=st.text_input('Виробник / джерело PCM',value=str(old27['pcm_reference']))
        with y:
            ts=st.number_input('T початку плавлення, °C',value=float(old27['pcm_solidus_c']))
            tl=st.number_input('T кінця плавлення, °C',value=float(old27['pcm_liquidus_c']))
            latent=st.number_input('Питома теплота плавлення, кДж/кг',min_value=0.1,value=float(old27['pcm_latent_kj_kg']))
            pcm_lam=st.number_input('Теплопровідність PCM, Вт/(м·К)',min_value=.001,
                value=float(old27['pcm_conductivity_w_m_k']),format='%.3f')
        with z:
            cp_s=st.number_input('c твердого PCM, кДж/(кг·К)',min_value=.01,value=float(old27['pcm_cp_solid_kj_kg_k']))
            cp_l=st.number_input('c рідкого PCM, кДж/(кг·К)',min_value=.01,value=float(old27['pcm_cp_liquid_kj_kg_k']))
            thickness=st.number_input('Ефективна товщина пластини PCM, м',min_value=.001,
                value=float(old27['pcm_plate_thickness_m']),step=.005,format='%.3f')
            h_pcm=st.number_input('h вода–капсула PCM, Вт/(м²·К), сценарій',min_value=1.0,
                value=float(old27['pcm_water_h_w_m2_k']),step=10.0)
        st.markdown('**Б. Конструкція бака та теплові межі**')
        x,y,z=st.columns(3)
        with x:
            st.markdown(f'T сушіння з даних продукту: **{t_dry:.1f} °C**')
            hx_approach=st.number_input('Мінімальний температурний напір HX, К',min_value=.1,
                value=float(old27['hx_min_approach_k']),step=1.0)
            hx_design=st.number_input('Розрахунковий напір HX, К (припущення)',min_value=.1,
                value=float(old27['hx_design_approach_k']),step=1.0,
                help='Напір «вода − повітря», за якого HX передає пікову потужність: '
                     'UA = Qпік/ΔT. За меншого напору потужність HX обмежена.')
            tmax=st.number_input('Верхня проєктна T бака, °C',value=float(old27['tank_max_c']))
            minwater=st.number_input('Мін. технологічний об’єм води, м³',min_value=.001,
                value=float(old27['water_volume_min_m3']),format='%.3f')
            maxvol=st.number_input('Макс. внутрішній об’єм бака, м³',min_value=.1,
                value=float(old27['tank_volume_limit_m3']))
        with y:
            ins_lam=st.number_input('λ ізоляції, Вт/(м·К)',min_value=.001,
                value=float(old27['insulation_conductivity_w_m_k']),format='%.3f')
            ins_thick=st.number_input('Товщина теплоізоляції, м',min_value=.001,
                value=float(old27['insulation_thickness_m']),format='%.3f')
            aspect=st.number_input('Відношення висоти бака до діаметра H/D',min_value=.2,
                value=float(old27['tank_aspect_h_d']))
            freeboard=st.number_input('Вільний об’єм бака, %',min_value=0.0,max_value=29.0,
                value=float(old27['tank_freeboard_fraction']*100),step=1.0)
            packing=st.number_input('Частка PCM в об’ємі модулів, %',min_value=1.0,max_value=100.0,
                value=float(old27['pcm_packing_fraction']*100))
        with z:
            h_inside=st.number_input('h вода–стінка бака, Вт/(м²·К)',min_value=1.0,
                value=float(old27['water_h_w_m2_k']))
            h_out=st.number_input('h бак–довкілля, Вт/(м²·К)',min_value=1.0,
                value=float(old27['outside_h_w_m2_k']))
            pipe_ua=st.number_input('Додаткові втрати трубопроводів UA, Вт/К',min_value=0.0,
                value=float(old27['extra_piping_ua_w_k']))
            eta_loop=st.number_input('ККД передачі колектор→бак (сценарій)',min_value=.01,max_value=1.0,
                value=float(old27['collector_loop_eff']))
            inlet_offset=st.number_input('T входу колектора − T бака, К',min_value=0.0,
                value=float(old27['collector_inlet_offset_k']))
            q_on=st.number_input('Поріг увімкнення колектора, Вт/м²',min_value=0.0,
                value=float(old27['collector_on_w_m2']))
        saved27=st.form_submit_button('Перевірити матеріал і конструктивні межі п.27',type='primary',
            use_container_width=True)
    cfg27=dict(old27)
    cfg27.update(water_density_kg_m3=rho_w,water_cp_kj_kg_k=cp_w,
        pcm_density_kg_m3=rho_pcm,pcm_cp_solid_kj_kg_k=cp_s,
        pcm_cp_liquid_kj_kg_k=cp_l,pcm_latent_kj_kg=latent,
        pcm_solidus_c=ts,pcm_liquidus_c=tl,pcm_conductivity_w_m_k=pcm_lam,
        pcm_plate_thickness_m=thickness,pcm_water_h_w_m2_k=h_pcm,
        pcm_packing_fraction=packing/100.0,insulation_conductivity_w_m_k=ins_lam,
        insulation_thickness_m=ins_thick,tank_aspect_h_d=aspect,
        water_h_w_m2_k=h_inside,outside_h_w_m2_k=h_out,
        tank_freeboard_fraction=freeboard/100.0,extra_piping_ua_w_k=pipe_ua,
        drying_air_c=t_dry,hx_min_approach_k=hx_approach,hx_design_approach_k=hx_design,tank_max_c=tmax,
        collector_loop_eff=eta_loop,collector_inlet_offset_k=inlet_offset,
        collector_on_w_m2=q_on,water_volume_min_m3=minwater,
        tank_volume_limit_m3=maxvol,pcm_reference=pcm_ref)
    if saved27:
        try:
            stage27_validate_design(cfg27)
            ewm,epm=stage27_energy_per_unit_design(cfg27)
            check27=stage27_derive_geometry_and_transfer(.3,80.0,cfg27,7.0)
        except Exception as err27:
            st.error('Некоректні дані п.27: '+str(err27))
        else:
            st.session_state['stage27_design_cfg']=cfg27
            for k in ('stage28_sizing_table','stage28_sizing_summary','stage28_recommended_profile',
                      'stage29_verified_profile','stage29_verified_summary'):
                st.session_state.pop(k,None)
            st.success('Дані збережено. Об’єм води й масу PCM визначатиме п.28.')
    if 'stage27_design_cfg' in st.session_state:
        c=st.session_state['stage27_design_cfg']
        ewm,epm=stage27_energy_per_unit_design(c)
        c1,c2,c3=st.columns(3)
        c1.metric('T припинення віддачі (сушіння)',f"{c['drying_air_c']+c['hx_min_approach_k']:.1f} °C")
        c2.metric('Корисна енергоємність води',f'{ewm:.2f} кВт·год/м³')
        c3.metric('Корисна енергоємність PCM',f'{epm*1000:.2f} кВт·год/т')
        st.info('Теплофізичні властивості PCM за замовчуванням — **непаспортні сценарні**. '
                'Для наукової валідації потрібні виробник, модель та властивості за температурою.')

# ---------------------------------------------------------------------
# 23. ЕТАП 28 — АВТОМАТИЧНИЙ ПІДБІР ТЕПЛОВОЇ ЄМНОСТІ
# ---------------------------------------------------------------------
with tab_storage_sizing:
    st.subheader('Етап 28. Автоматичний розрахунок V води, m PCM та геометрії бака')
    st.caption('Кожен варіант перевіряється часовою моделлю з реальною погодою, '
              'тепловтратами за габаритами та початковим станом без безоплатного «100 % SOC». '
              'Результат без попереднього заряду може бути: «фізично неможливо».')
    st.latex(r'E_{def,max}=\max_{i\le j}\sum_{k=i}^{j}'
             r'[\dot Q_{load,k}-\dot Q_{col,ref,k}]\Delta t')
    st.latex(r'E_{design}=K_{res}E_{def,max}/\eta_{use},\quad '
             r'V_w=\max(V_{w,min},(1-s)E_{design}/e_w),\;'
             r'm_{pcm}=sE_{design}/e_{pcm}')
    if not all(k in st.session_state for k in ('stage26_load_profile','stage27_design_cfg',
                                              'stage25_collector_parameters','stage26_precharge_profile')):
        st.info('Спочатку сформуй п.26 і збережи властивості/обмеження у п.27.')
    else:
        prior28=st.session_state.get('stage28_sizing_opts',{})
        with st.form('stage28_sizing_form'):
            c1,c2=st.columns(2)
            with c1:
                reserve28=st.number_input('Коефіцієнт проєктного запасу',min_value=1.0,
                    max_value=5.0,value=float(prior28.get('reserve',1.25)),step=.05)
            with c2:
                utilization28=st.number_input('Розрахункова частка використання запасу',
                    min_value=.1,max_value=1.0,value=float(prior28.get('utilization',.90)),step=.05)
            clicked28=st.form_submit_button('Підібрати бак за результатами п.26–27',
                type='primary',use_container_width=True)
        if clicked28:
            try:
                tbl28,rep28,prof28=stage28_auto_size_storage(
                    st.session_state['stage26_load_profile'],
                    st.session_state['stage26_precharge_profile'],
                    st.session_state['stage27_design_cfg'],
                    st.session_state['stage25_collector_parameters'],
                    int(model_step_minutes),float(reserve28),float(utilization28))
            except Exception as err28:
                st.error('Помилка підбору п.28: '+str(err28))
                for k in ('stage28_sizing_table','stage28_sizing_summary','stage28_recommended_profile'):
                    st.session_state.pop(k,None)
            else:
                st.session_state['stage28_sizing_opts']={'reserve':reserve28,'utilization':utilization28}
                st.session_state['stage28_sizing_table']=tbl28
                st.session_state['stage28_sizing_summary']=rep28
                st.session_state['stage28_recommended_profile']=prof28
                st.session_state.pop('stage29_verified_profile',None)
                st.session_state.pop('stage29_verified_summary',None)
        if 'stage28_sizing_table' in st.session_state:
            rep=st.session_state['stage28_sizing_summary']
            c1,c2,c3=st.columns(3)
            c1.metric('Попередній безперервний дефіцит',f"{rep['maximum_consecutive_deficit_kwh']:.2f} кВт·год")
            c2.metric('Початкова цільова ємність',f"{rep['initial_target_kwh']:.2f} кВт·год")
            c3.metric('Попередній заряд',f"{rep['precharge_hours']:.0f} год")
            st.dataframe(st.session_state['stage28_sizing_table'].rename(columns={
              'pcm_energy_share_pct':'Частка енергоємності PCM, %',
              'water_volume_m3':'V води, м³','pcm_mass_kg':'m PCM, кг',
              'tank_internal_volume_m3':'Повний об’єм бака, м³',
              'nominal_capacity_kwh':'Номінальна ємність, кВт·год',
              'heat_shortfall_kwh':'Дефіцит, кВт·год','coverage_pct':'Покриття, %',
              'solar_precharge_kwh':'Заряд до сушіння, кВт·год',
              'feasible':'Результат','status':'Пояснення'}),hide_index=True)
            if rep['found']:
                x=rep['recommended']; st.success('Знайдено умовно прийнятну комбінацію '
                    '«вода+PCM» серед проаналізованих часток за найменшим внутрішнім об’ємом.')
                c1,c2,c3,c4=st.columns(4)
                c1.metric('V води',f"{x['water_volume_m3']:.3f} м³")
                c2.metric('m PCM',f"{x['pcm_mass_kg']:.1f} кг")
                c3.metric('Повний бак',f"{x['tank_internal_volume_m3']:.3f} м³")
                c4.metric('Покриття',f"{x['heat_coverage_pct']:.2f} %")
            else:
                st.error('За наданих умов варіант повного покриття не знайдений. '
                    'Це може означати недостатнє передзаряджання, малу площу колектора, '
                    'обмежений об’єм бака або нестачу початкового теплозапасу.')
            st.caption('0 % PCM — лише контрольне порівняння, не рекомендована конструкція за патентом.')
            st.caption('UA теплообмінника = пікова потреба / розрахунковий напір HX (припущення п.27). '
                'Остаточний проєкт HX виконується на наступному етапі.')
            st.download_button('CSV: варіанти бака п.28',
                data=dataframe_to_csv_bytes(st.session_state['stage28_sizing_table']),
                file_name='stage28_tank_autosizing.csv',mime='text/csv')

# ---------------------------------------------------------------------
# 24. ЕТАП 29 — НЕСТАЦІОНАРНА ВЕРИФІКАЦІЯ ОБРАНОЇ КОНФІГУРАЦІЇ
# ---------------------------------------------------------------------
with tab_storage_verification:
    st.subheader('Етап 29. Нестаціонарна перевірка підібраного акумулятора')
    st.latex(r'C_w\dot T_w=\dot Q_{col}-\dot Q_{HX}-UA_{tank}(T_w-T_a)-\dot Q_{pcm}')
    st.latex(r'm_{pcm}\dot h_{pcm}=\dot Q_{pcm},\;'
             r'\dot Q_{pcm}=UA_{pcm}(T_w-T_{pcm})')
    st.latex(r'\mathrm{SOC}=\mathrm{clip}\left('\
             r'\frac{U(T_w,T_{pcm})-U(T_{cut},T_{cut})}'
             r'{U(T_{max},T_{max})-U(T_{cut},T_{cut})},0,1\right)')
    st.latex(r'\dot Q_{HX}\le UA_{HX}(T_w-T_{air}),\quad T_w>T_{air}+\Delta T_{HX,min},\quad '
             r'UA_{HX}=\frac{\dot Q_{max}}{\Delta T_{HX,des}}')
    st.caption('Tair — T сушіння вдень або нічна уставка камери з п.26 вночі. '
               'SOC відлічується від денної Tcut, тому вночі віддача можлива й за SOC = 0 %.')
    if 'stage28_sizing_summary' not in st.session_state:
        st.info('Спочатку виконай підбір п.28.')
    elif not st.session_state['stage28_sizing_summary']['found']:
        st.warning('Немає підібраного конфігураційного варіанта для перевірки. '
                   'Зміни період попереднього заряду або конструктивні обмеження.')
    else:
        if st.button('Повторно змоделювати обраний бак',type='primary',use_container_width=True):
            cfg29=st.session_state['stage27_design_cfg']
            rec=st.session_state['stage28_sizing_summary']['recommended']
            full=pd.concat([st.session_state['stage26_precharge_profile'],
                st.session_state['stage26_load_profile']])
            try:
                prof29,summ29=simulate_stage29_tank(full,rec['water_volume_m3'],
                    rec['pcm_mass_kg'],cfg29,st.session_state['stage25_collector_parameters'],
                    int(model_step_minutes))
            except Exception as err29:
                st.error('П.29: '+str(err29))
            else:
                st.session_state['stage29_verified_profile']=prof29
                st.session_state['stage29_verified_summary']=summ29
        if 'stage29_verified_profile' in st.session_state:
            p29=st.session_state['stage29_verified_profile']
            s29=st.session_state['stage29_verified_summary']
            c1,c2,c3,c4=st.columns(4)
            c1.metric('Покриття теплової потреби',f"{s29['heat_coverage_pct']:.2f} %")
            c2.metric('Дефіцит',f"{s29['heat_shortfall_kwh']:.3f} кВт·год")
            c3.metric('SOC на старті сушіння',f"{s29['soc_at_drying_start_pct']:.1f} %")
            c4.metric('Розрахований UA втрат бака',f"{s29['tank_ua_w_k']:.2f} Вт/К")
            st.markdown('**Температури води й PCM**')
            st.line_chart(p29[['stage29_water_temp_c','stage29_pcm_temp_c']].rename(
                columns={'stage29_water_temp_c':'Вода, °C',
                         'stage29_pcm_temp_c':'PCM, °C'}))
            st.markdown('**SOC та частка розплавленого PCM**')
            st.line_chart(p29[['stage29_soc_pct','stage29_pcm_liquid_pct']].rename(
                columns={'stage29_soc_pct':'SOC, %',
                         'stage29_pcm_liquid_pct':'PCM рідкий, %'}))
            st.markdown('**Теплові потоки**')
            st.line_chart(p29[['stage29_collector_charge_kw','stage29_demand_kw',
                'stage29_to_dryer_kw','stage29_deficit_kw']].rename(columns={
                'stage29_collector_charge_kw':'Колектор → бак, кВт',
                'stage29_demand_kw':'Потреба, кВт',
                'stage29_to_dryer_kw':'Бак → сушарка, кВт',
                'stage29_deficit_kw':'Дефіцит, кВт'}))
            st.caption(f"Енергетична нев’язка всього горизонту: "
                f"{s29['energy_balance_residual_kwh']:.8f} кВт·год. "
                f"Потужність обмежував теплообмінник: {s29['hx_limited_hours']:.1f} год.")
            if s29['pcm_lumped_validity_warning']:
                st.warning(f"Bi PCM ≈ {s29['pcm_biot']:.2f} > 0,1. "
                    'Ізотермічний PCM-вузол не має підстав вважатися просторово однорідним. '
                    'Для достовірної швидкості заряду/розряду потрібна розподілена модель '
                    'теплопровідності капсули або експериментально визначений UA.')
            st.warning('Додатний результат — перевірка ПРОЄКТНОГО сценарію за ідеалізованими '
                'властивостями PCM та спрощеним HX. Це ще не валідована установка. '
                'До остаточного підбору необхідні реальні дані PCM і тепловий розрахунок HX.')
            st.download_button('CSV: динамічний профіль п.29',
                data=dataframe_to_csv_bytes(p29),file_name='stage29_storage_verification.csv',
                mime='text/csv')

# =====================================================================
# 25–33. ЕТАПИ 30–46 ТА ЕКСПОРТ
# =====================================================================
STAGE30_RESULT_KEYS = ('stage30_fingerprint', 'stage30_base', 'stage39_design', 'stage38_profile', 'stage38_summary', 'stage36_night_table', 'stage39_equipment',
    'stage39_checks', 'stage39_reserve', 'stage40_table', 'stage40_sources', 'stage40_patent', 'stage41_table', 'stage41_overall', 'stage42_table', 'stage42_best', 'stage42_sensitivity',
    'stage42_mc_samples', 'stage42_mc_summary', 'stage45_verification', 'stage45_step', 'stage45_cross', 'stage46_summary_table',
    'cycle_table', 'cycle_cases', 'cycle_profile', 'cycle_batches', 'cycle_reload', 'cycle_sources', 'loads_fingerprint', 'loads_time_table', 'loads_summary',
    'advice_table', 'advice_sun', 'advice_info', 'season_table', 'season_loads', 'season_info')


def loads_ui() -> None:
    """Час на всі завантаження: вкладки 2 і 34."""
    info = st.session_state.get('loads_summary')
    if not info:
        st.caption('Час до висихання з’явиться тут після розрахунку у вкладці 25.')
        return
    c = st.columns(3)
    c[0].metric(f"Час до висихання, завантажень: {info['loads']}", f"{info['hours']:.1f} год" if info['dry'] else '—')
    c[1].metric('Готово', info['ready'])
    c[2].metric('З них чистого сушіння', f"{info['drying_h']:.1f} год")
    st.dataframe(st.session_state['loads_time_table'].round({'Час на всі завантаження, год': 1, 'Чисте сушіння, год': 1}).round(2), hide_index=True)
    if not info['safe']:
        st.warning('За слабкого сонця бракує електроенергії або є конденсат: дивись останні стовпці таблиці. Щоб програма підібрала автономне обладнання, обери у вкладці 27 дію «Підігрів і провітрювання».'
                   if st.session_state.get('s36_night') != NIGHT_AUTONOMOUS else 'За слабкого сонця бракує електроенергії або є конденсат: дивись останні стовпці таблиці.')


def advice_ui(b, d, night, clock, finger) -> None:
    """Вкладка 2: чи завантажувати партію за прогнозом погоди."""
    st.markdown('#### Чи завантажувати партію? Порада за прогнозом')
    if d is None:
        st.caption('Порада з’явиться після розрахунку у вкладці 25.')
        return
    tz = b['index'][0].tz
    now = pd.Timestamp.now(tz=tz)
    begin = process_start_time
    today = now.date() if now.time() < (datetime.combine(now.date(), begin) + timedelta(hours=1)).time() else now.date() + timedelta(days=1)
    c = st.columns(2)
    day = c[0].date_input('Коли плануєш завантажити', value=today, min_value=now.date(), max_value=now.date() + timedelta(days=9), key='advice_date',
                          help='Це окрема дата: вона не змінює дату початку процесу вище.')
    limit = float(c[1].number_input('Найдовше сушіння партії, год (припущення)', min_value=6.0, max_value=120.0, value=36.0, step=2.0, key='load_limit_h',
                                    help='Якщо партія сохне довше, вона може зіпсуватися. Межу треба підтвердити дослідом або джерелом.'))
    first = max(pd.Timestamp(datetime.combine(day, begin), tz=tz), now.ceil(f"{b['step_min']}min"))
    key = (finger, str(day), limit)
    if st.button('Отримати прогноз і пораду', type='primary', key='advice_btn'):
        try:
            with st.spinner('Прогноз погоди й розрахунок партій…'):
                table, sun, info = advice_make(b, d, fetch_open_meteo_forecast(latitude, longitude, str(tz)), first, latitude, longitude, day_start_time, day_end_time,
                                               reload_hours, loads_count, night, clock, limit, now)
            st.session_state.update({'advice_table': table, 'advice_sun': sun, 'advice_info': dict(info, key=key, made=now.strftime('%d.%m %H:%M'))})
        except RuntimeError as exc:
            for k in ('advice_table', 'advice_sun', 'advice_info'):
                st.session_state.pop(k, None)
            st.error(str(exc))
    info = st.session_state.get('advice_info')
    if not info:
        return
    if info['key'] != key:
        st.caption('Дату або межу змінено: онови пораду кнопкою вище.')
        return
    later = f" Наступна нагода за прогнозом — {info['later']}." if info['later'] else f" До {info['checked']} включно доброго дня за прогнозом немає."
    if info['now'] >= info['loads']:
        st.success(f"Завантажуй {info['first']}. За прогнозом висохнуть усі партії ({info['loads']}), остання — {info['ready']}.")
    elif info['now']:
        st.warning(f"Завантажуй лише {'першу партію' if info['now'] == 1 else 'перші ' + str(info['now']) + ' партії'}, готово {info['ready']}. Наступну не завантажуй: "
                   + ('прогнозу на неї не вистачає.' if info['unknown'] else f"вона сохла б довше за {info['limit_h']:.0f} год.{later}"))
    elif info['unknown']:
        st.warning('Прогнозу не вистачає, щоб оцінити цю партію. Обери ближчу дату.')
    else:
        st.error(f"Не завантажуй {info['first']}: партія сохла б довше за {info['limit_h']:.0f} год.{later}")
    if info['far']:
        st.caption('До цієї дати понад добу, тому порада орієнтовна: перевір ще раз напередодні або вранці.')
    st.dataframe(st.session_state['advice_table'].round(1), hide_index=True)
    st.caption('Сонце за 2 доби — від моменту завантаження до кінця наступної доби, на площину колектора.')
    st.dataframe(st.session_state['advice_sun'].round(1).set_index('Доба').T)
    st.caption(f"Прогноз отримано {info['made']}. Перед кожною наступною партією онови пораду. Ріж яблука лише після дозволу. " if MAT['key'] == 'apple' else
               f"Прогноз отримано {info['made']}. Перед кожною наступною партією онови пораду.")
    st.caption('Погода: [Open-Meteo](https://open-meteo.com/), CC BY 4.0, безкоштовно для некомерційного використання.')


def season_ui(b, d, night, clock, finger) -> None:
    """Вкладка 34: скільки партій висохло б за той самий період у минулі роки."""
    st.markdown('#### Перевірка за минулі роки')
    st.caption('Для кожного року програма бере погоду NASA POWER і щоразу вирішує за правилом 38.7, завантажувати партію чи чекати до наступного ранку. '
               'Погоду вважаємо відомою наперед, тому справжній результат буде трохи гіршим.')
    c = st.columns(3)
    since = c[0].date_input('Період з (рік не враховується)', value=date(2025, 8, 1), key='season_since')
    until = c[1].date_input('Період до', value=date(2025, 9, 30), key='season_until')
    years = int(c[2].number_input('Кількість років', min_value=1, max_value=20, value=10, step=1, key='season_years'))
    limit = float(st.session_state.get('load_limit_h', 36.0))
    key = (finger, since.strftime('%m-%d'), until.strftime('%m-%d'), years, limit)
    if st.button('Перевірити за минулі роки', key='season_btn'):
        bar = st.progress(0.0, 'Погода NASA POWER…')
        table, loads, skipped = season_check(b, d, since, until, process_start_time, years, latitude, longitude, day_start_time, day_end_time, reload_hours, night, clock, limit,
                                             lambda x, text: bar.progress(min(1.0, x), text))
        bar.empty()
        for k in ('season_table', 'season_loads', 'season_info'):
            st.session_state.pop(k, None)
        if len(table):
            st.session_state.update({'season_table': table, 'season_loads': loads, 'season_info': dict(key=key, skipped=skipped, limit_h=limit)})
        else:
            st.error('NASA POWER не повернув даних за цей період. Спробуй пізніше або обери інші дати.')
    info = st.session_state.get('season_info')
    if not info:
        return
    if info['key'] != key:
        st.caption('Умови змінено: повтори перевірку кнопкою вище.')
        return
    t = st.session_state['season_table']
    late, total = int(t.iloc[:, 7].sum()), int(t['Без правила: завантажено'].sum())
    worst = t.loc[t['Партій висушено'].idxmin()]
    c = st.columns(3)
    c[0].metric('Партій за період, у середньому', f"{t['Партій висушено'].mean():.1f}")
    c[1].metric('Найгірший рік', f"{int(worst['Рік'])}: {int(worst['Партій висушено'])}")
    c[2].metric(f"Без правила: довше за {info['limit_h']:.0f} год", f'{late} з {total}')
    st.markdown('**Графік Ц.6 — кількість партій, висушених за період**')
    st.altair_chart(season_chart(t))
    st.dataframe(t.round(1), hide_index=True)
    if info['skipped']:
        st.caption('Немає повних даних за роки: ' + ', '.join(map(str, info['skipped'])) + '.')
    c = st.columns(2)
    with c[0]:
        stage30_csv('CSV: минулі роки', t, 'season_years.csv')
    with c[1]:
        stage30_csv('CSV: усі партії', st.session_state['season_loads'], 'season_loads.csv')


def stage30_formulas_ui(stage: int) -> None:
    if STAGE_FORMULAS[stage]:
        with st.expander(f'Формули етапу {stage}'):
            for num, title, formula, notes in STAGE_FORMULAS[stage]:
                st.markdown(f'**Формула {num} — {title}**')
                st.latex(stage_markup_to_latex(formula))
                st.caption(('Позначення: ' if notes.startswith('$') else '') + stage_text_to_markdown(notes))


def stage30_params_ui(stages: tuple) -> None:
    keys = [k for k, v in STAGE30_PARAMS.items() if v[0] in stages]
    with st.expander('Вихідні припущення: ' + ', '.join(f'етап {s}' for s in stages) + ' (можна змінити)'):
        cols = st.columns(3)
        for i, k in enumerate(keys):
            _, name, value, lo, hi, step, note = STAGE30_PARAMS[k]
            cols[i % 3].number_input(name, min_value=float(lo), max_value=float(hi), value=float(value), step=float(step), key='p30_' + k, help=note)


def stage30_csv(label: str, frame: pd.DataFrame, name: str) -> None:
    st.download_button(label, data=dataframe_to_csv_bytes(frame), file_name=name, mime='text/csv', key='dl_' + name)


def stage30_pair(label: str, options: list, index: int, key: str, help_text: str = ''):
    return st.radio(label, options, index=index, key=key, horizontal=True, help=help_text or None)


with tab_heat_exchanger:
    st.subheader('Етапи 30–31. Теплообмінник, повітряний і водяні тракти')
    st.caption('Етапи 30–41 рахуються автоматично за вихідними даними етапів 1–27. Значення з позначкою «Припущення» треба замінити паспортними.')
    prev30 = st.session_state.get('stage30_options', {})
    c1, c2 = st.columns(2)
    with c1:
        mode30 = st.radio('Швидкість повітря та площа колектора', ['Підібрати автоматично (етап 42)', 'Взяти з етапів 14 і 25'], key='s30_mode')
    with c2:
        share30_default = 40.0
        rep28 = st.session_state.get('stage28_sizing_summary')
        if rep28 and rep28.get('found'):
            share30_default = float(rep28['recommended_pcm_energy_share_pct'])
        share30 = st.number_input('Частка енергоємності бака, яку дає PCM, %', min_value=0.0, max_value=90.0, value=share30_default, step=5.0, key='s30_share',
                                  help='Початкове значення — рекомендація етапу 28.')
    params30 = {k: float(st.session_state.get('p30_' + k, v[2])) for k, v in STAGE30_PARAMS.items()}
    night30 = st.session_state.get('s36_night', 'Провітрювання')
    night_dry30 = bool(st.session_state.get('s36_night_dry', False))
    opt30 = dict(v=st.session_state.get('s42_v', [0.15, 0.20, 0.25, 0.30, 0.40, 0.50]), t=st.session_state.get('s42_t', [float(product['target_drying_temp_c'])]),
                 a=st.session_state.get('s42_a', [4, 6, 8, 10, 12, 15]), spread=float(st.session_state.get('s42_spread', 2.0)),
                 w={k: float(st.session_state.get('s42_w_' + k, d)) for k, d in (('sec', 0.35), ('hours', 0.15), ('area', 0.25), ('tank_l', 0.25))})
    base30 = None
    if 'latitude' not in st.session_state and 'latitude' in globals():
        st.session_state['latitude'], st.session_state['longitude'] = float(latitude), float(longitude)
    try:
        base30 = stage30_collect_base(st.session_state, product, float(initial_mass_kg), int(model_step_minutes), params30)
    except (ValueError, KeyError) as exc30:
        for k in STAGE30_RESULT_KEYS:
            st.session_state.pop(k, None)
        st.info(str(exc30) if isinstance(exc30, ValueError) else f'Немає даних попередніх етапів: {exc30}')
    if base30 is not None:
        import hashlib
        finger30 = hashlib.sha256(repr((sorted((k, repr(v)) for k, v in base30.items()), mode30, share30, night30, night_dry30, opt30, loads_count, reload_hours, day_start_time, day_end_time)).encode()).hexdigest()
        if st.session_state.get('stage30_fingerprint') != finger30:
            for k in STAGE30_RESULT_KEYS:
                st.session_state.pop(k, None)
            # Обладнання підбирають за звичайний день (за годинником), а сонце керує лише роботою: інакше заради ранньої години зростали б бак і ФЕМ.
            size30 = dict(base30, day=[False] * base30['n0'] + [is_day_mode(t, span_start, span_end) for t in base30['index'][base30['n0']:]])
            try:
                with st.spinner('Розрахунок етапів 30–46…'):
                    best30 = None
                    if mode30.startswith('Підібрати'):
                        table42, best30 = stage42_optimize(size30, share30 / 100, opt30['v'], opt30['t'], opt30['a'], opt30['w'], opt30['spread'], night=night30)
                        st.session_state['stage42_table'] = table42
                        if best30 is None:
                            raise ValueError('Жоден варіант не задовольняє обмеження етапу 42. Додай більшу площу колектора, зменш вимогу до розрахункової погоди '
                                             '(етап 39) або збільш допустиму нерівномірність вологості.')
                        st.session_state['stage42_best'] = best30
                        point30 = dict(v=best30['v'], tdry=best30['tdry'], area=best30['area'])
                    else:
                        point30 = {}
                    # Яблука вночі сохнуть, доки вистачає теплоти бака; сам бак підбирається за денною потребою.
                    sized30 = stage39_size_tank(size30, share30 / 100, night=night30, allow_night_drying=night_dry30 and MAT['key'] == 'wheat', **point30)
                    if sized30 is None:
                        raise ValueError(f"За розрахункової погоди ({100 * params30['design_sun']:.0f} % випромінювання) бак не прогрівається для швидкості "
                                         f"{point30.get('v', base30['v']):.2f} м/с. Обери автоматичний підбір, меншу швидкість або більшу площу колектора.")
                    more30 = loads_weather(base30, latitude, longitude, day_start_time, day_end_time)
                    design30 = stage39_complete_design(size30, sized30[0], night=night30, allow_night_drying=night_dry30, cycle=(more30, reload_hours, loads_count))
                    prof38, sum38 = simulate_dryer_stage38(base30, design30, night=night30, allow_night_drying=night_dry30, exergy=True)
                    rows36 = []
                    for mode36 in NIGHT_MODES:
                        s36 = simulate_dryer_stage38(base30, design30, night=mode36, allow_night_drying=night_dry30)[1]
                        rows36.append({'Режим без сушіння': mode36, 'Найменший запас до точки роси, К': s36['min_dew_margin_k'], 'Конденсат, г': 1000 * s36['condensate_kg'],
                                       'Винесено провітрюванням, г': 1000 * s36['night_vent_water_kg'], 'Кінцева вологість, % w.b.': s36['final_moisture_wb_pct'],
                                       'Теплота підігріву, кВт·год': s36['energy']['night_hx']})
                    res39, enough39 = stage39_reserve_check(base30, design30, night30, night_dry30)
                    ver45, step45 = stage45_verification(base30, design30, night30)
                    st.session_state.update({
                        'stage39_design': design30, 'stage38_profile': prof38, 'stage38_summary': sum38, 'stage36_night_table': pd.DataFrame(rows36),
                        'stage39_equipment': stage39_equipment_table(base30, design30), 'stage39_checks': stage39_checks(base30, design30, sum38),
                        'stage39_reserve': res39, 'stage39_reserve_pv': {'pv_kw': enough39}, 'stage40_table': stage40_indicators(base30, design30, sum38),
                        'stage40_sources': stage40_source_scenarios(base30, design30, sum38, enough39, night30, night_dry30), 'stage40_patent': stage40_patent_balance(sum38), 'stage41_table': stage41_exergy_table(sum38), 'stage41_overall': stage41_overall(sum38),
                        'stage42_sensitivity': stage42_sensitivity(base30, design30, night30), 'stage45_verification': ver45, 'stage45_step': step45})
                    st.session_state['stage46_summary_table'] = stage46_summary(base30, design30, sum38, st.session_state['stage41_overall'])
                    st.session_state['stage30_fingerprint'] = finger30
            except ValueError as exc30:
                st.error(str(exc30))
                for k in ('stage39_design', 'stage38_profile', 'stage38_summary'):
                    st.session_state.pop(k, None)
    ready30 = base30 is not None and 'stage38_summary' in st.session_state
    if ready30:
        loads_key = finger30
        if st.session_state.get('loads_fingerprint') != loads_key:
            for k in ('loads_time_table', 'loads_summary', 'cycle_table', 'cycle_cases', 'cycle_profile', 'cycle_batches', 'cycle_reload', 'cycle_sources', 'advice_table', 'advice_sun', 'advice_info', 'season_table', 'season_loads', 'season_info'):
                st.session_state.pop(k, None)
            try:
                with st.spinner('Розрахунок часу на всі завантаження…'):
                    more30 = loads_weather(base30, latitude, longitude, day_start_time, day_end_time)
                    table_l, info_l = loads_time(base30, st.session_state['stage39_design'], more30, reload_hours, loads_count, night30, night_dry30)
                    st.session_state.update({'loads_time_table': table_l, 'loads_summary': info_l, 'loads_fingerprint': loads_key,
                                             'stage46_summary_table': loads_add_summary(st.session_state['stage46_summary_table'], info_l)})
            except (RuntimeError, ValueError) as exc_l:
                st.error(f'Час на всі завантаження не пораховано: {exc_l}')
    with loads_slot:
        loads_ui()
    with advice_slot:
        advice_ui(base30, st.session_state['stage39_design'] if ready30 else None, night30, night_dry30, finger30 if ready30 else None)
    if ready30:
        d30, s38, p38 = st.session_state['stage39_design'], st.session_state['stage38_summary'], st.session_state['stage38_profile']
        if mode30.startswith('Підібрати') and (abs(d30['v'] - base30['v']) > 1e-6 or abs(d30['area'] - float(base30['col']['gross_area_m2'])) > 1e-6):
            st.warning(f"Етапи 30–46 пораховано для підібраних v = {d30['v']:.2f} м/с, T = {d30['tdry']:.0f} °C, A = {d30['area']:.0f} м². "
                       f"На етапах 14–29 зараз v = {base30['v']:.2f} м/с, T = {base30['tdry']:.0f} °C, A = {float(base30['col']['gross_area_m2']):.0f} м². "
                       'Щоб узгодити їх, задай ті самі значення у вкладках 9 і 20.')
        hx, ae = d30['hx'], d30['aero']
        st.markdown('#### Етап 30. ' + STAGE_TITLES[30])
        c = st.columns(4)
        c[0].metric('Розрахункова потужність HX', f"{hx['q_design_kw']:.2f} кВт")
        c[1].metric('UA', f"{hx['ua_w_k']:.0f} Вт/К")
        c[2].metric('Площа ребристої поверхні', f"{hx['area_m2']:.1f} м²")
        c[3].metric('Витрата води', f"{d30['hyd_hx']['flow_l_h']:.0f} л/год")
        st.dataframe(pd.DataFrame([('Повітря на вході / виході, °C', f"{hx['t_air_in_c']:.1f} / {hx['t_air_out_c']:.1f}"), ('Вода на вході / виході, °C', f"{hx['t_water_in_c']:.1f} / {hx['t_water_out_c']:.1f}"),
            ('Ефективність ε', f"{hx['eps_design']:.3f}"), ('NTU', f"{hx['ntu']:.2f}"), ('ΔT логарифмічний, К', f"{hx['lmtd_k']:.1f}"),
            ('Поправка F на перехресну течію', f"{hx['lmtd_f']:.3f}")], columns=['Параметр', 'Значення']), hide_index=True)
    stage30_formulas_ui(30)
    stage30_params_ui((30,))
    if ready30:
        st.markdown('#### Етап 31. ' + STAGE_TITLES[31])
        c = st.columns(4)
        c[0].metric('Витрата повітря', f"{ae['flow_m3_h']:.0f} м³/год")
        c[1].metric('Опір тракту', f"{ae['dp_total_pa']:.0f} Па")
        c[2].metric('Вентилятор', f"{ae['fan_w']:.0f} Вт")
        c[3].metric('Насоси: колектор / HX', f"{d30['hyd_col']['pump_w']:.0f} / {d30['hyd_hx']['pump_w']:.0f} Вт")
        st.dataframe(pd.DataFrame([{'Ділянка': k, 'Втрата тиску, Па': v, 'Частка, %': 100 * v / ae['dp_total_pa']} for k, v in ae['dp_parts_pa'].items()]).round(1), hide_index=True)
        st.dataframe(pd.DataFrame([{'Контур': n, 'Витрата, л/год': h['flow_l_h'], 'Труба, мм': h['pipe_d_mm'], 'Швидкість, м/с': h['velocity_m_s'], 'Опір, кПа': h['dp_kpa'], 'Напір, м': h['head_m'],
            'Насос, Вт': h['pump_w']} for n, h in (('Колектор — бак', d30['hyd_col']), ('Бак — HX', d30['hyd_hx']))]).round(2), hide_index=True)
        st.caption(f"Скибки {1000 * ae['layer_real_m']:.1f} мм закривають {100 * ae['coverage']:.0f} % площі лотків." if MAT['key'] == 'apple' else f"Дійсна товщина шару за насипною густиною: {1000 * ae['layer_real_m']:.1f} мм. Контроль за Ergun: {ae['bed_ergun_pa_m']:.0f} Па/м проти {ae['bed_grad_pa_m']:.0f} Па/м за ASABE D272.3.")
        if not ae['bed_in_range']:
            st.warning('Швидкість вища за 0,203 м/с: опір шару є екстраполяцією даних ASABE D272.3.')
    stage30_formulas_ui(31)
    stage30_params_ui((31,))

with tab_electric:
    st.subheader('Етапи 32–34. Фотоелектричні модулі, навантаження та АКБ')
    if not ready30:
        st.info('Спершу має бути виконано розрахунок у вкладці 25.')
    else:
        el = d30['electric']
        c = st.columns(4)
        c[0].metric('ФЕМ', f"{1000 * d30['pv_kwp']:.0f} Вт")
        c[1].metric('АКБ', f"{d30['bat_kwh']:.1f} кВт·год")
        c[2].metric('Спожито за весь ряд', f"{s38['energy']['load']:.2f} кВт·год")
        c[3].metric('Найменший SOC АКБ', f"{s38['min_battery_soc_pct']:.0f} %")
        if not el['found']:
            st.error('У перевірених межах не знайдено ФЕМ та АКБ, які повністю покривають навантаження.')
        if s38['electric_unmet_kwh'] > 1e-6:
            st.warning(f"Непокрита електрична потреба: {s38['electric_unmet_kwh']:.3f} кВт·год.")
        st.markdown('**Графік 32.1 — вироблення ФЕМ і навантаження, кВт**')
        st.line_chart(p38[['pv_kw', 'electric_load_kw', 'pv_curtailed_kw']].rename(columns={'pv_kw': 'ФЕМ', 'electric_load_kw': 'Навантаження', 'pv_curtailed_kw': 'Невикористано'}))
        st.markdown('**Графік 34.1 — SOC акумуляторної батареї, %**')
        st.line_chart(p38[['battery_soc_pct']].rename(columns={'battery_soc_pct': 'SOC АКБ'}))
        e = s38['energy']
        st.dataframe(pd.DataFrame([('Вентилятор', d30['aero']['fan_w'], e['fan']), ('Насос колекторного контуру', d30['hyd_col']['pump_w'], e['pump_c']),
            ('Насос контуру HX', d30['hyd_hx']['pump_w'], e['pump_h']), ('Контролер, датчики, клапани', params30['p_ctrl'], e['ctrl']), ('ТЕН', 1000 * d30['ten_kw'], e['ten'])],
            columns=['Споживач', 'Потужність, Вт', 'Енергія, кВт·год']).round(3), hide_index=True)
        st.caption(f"ФЕМ та АКБ підібрано за розрахункової погоди ({100 * params30['design_sun']:.0f} % випромінювання); графіки побудовано за фактичною. ТЕН у підбір ФЕМ не входить — див. етап 39.")
    for n30 in (32, 33, 34):
        stage30_formulas_ui(n30)
    stage30_params_ui((32, 33, 34))

with tab_coupled_system:
    st.subheader('Етапи 35–38. Автоматичне керування та спряжена модель')
    c1, c2 = st.columns(2)
    c1.selectbox('Дія, коли сушіння не триває', list(NIGHT_MODES), index=1, key='s36_night', help='Вмикається, лише коли запас до точки роси менший за заданий у продукті. «Підігрів і провітрювання» ще й підбирає АКБ та ФЕМ на автономну роботу в похмуру погоду.')
    c2.checkbox('Дозволити сушіння вночі за рахунок бака', value=False, key='s36_night_dry')
    if not ready30:
        st.info('Спершу має бути виконано розрахунок у вкладці 25.')
    else:
        c = st.columns(4)
        c[0].metric('Партію висушено', 'так' if s38['finished'] else 'НІ')
        c[1].metric('Тривалість сушіння', f"{s38['drying_hours']:.2f} год")
        c[2].metric('Очікування нагріву', f"{s38['waiting_hours']:.2f} год")
        c[3].metric('Кінцева вологість', f"{s38['final_moisture_wb_pct']:.2f} % w.b.")
        st.markdown('#### Етап 35. Що вирішила програма')
        st.dataframe(p38.groupby(['phase', 'storage_mode'], sort=False).size().mul(base30['step_min'] / 60).rename('Годин').reset_index().rename(columns={'phase': 'Період', 'storage_mode': 'Режим бака'}), hide_index=True)
        st.markdown('**Графік 35.1 — теплові потоки, кВт**')
        st.line_chart(p38[['collector_to_tank_kw', 'tank_to_air_kw', 'heater_kw', 'recuperated_kw']].rename(columns={'collector_to_tank_kw': 'Колектор → бак', 'tank_to_air_kw': 'Бак → повітря', 'heater_kw': 'ТЕН', 'recuperated_kw': 'Рекуператор'}))
        st.markdown('**Узгодження теплових потоків за заявкою, кВт·год (усі kᵢ = 1)**')
        st.dataframe(st.session_state['stage40_patent'].round(3), hide_index=True)
        st.caption('Ліва й права частини збігаються, бо це баланс енергії. «Невикористаний резерв колектора» показує, на скільки ліва частина могла бути більшою, тобто запас нерівності.')
        st.markdown('#### Етап 36. Камера, коли сушіння не триває')
        st.dataframe(st.session_state['stage36_night_table'].round(2), hide_index=True)
        st.line_chart(p38.loc[p38['phase'] == 'Робочий цикл', ['dew_margin_k']].rename(columns={'dew_margin_k': 'Запас до точки роси на стінці, К'}))
        st.markdown('#### Етапи 37–38. Продукт, повітря, бак')
        w38 = p38[p38['phase'] == 'Робочий цикл']
        st.markdown('**Графік 37.1 — вологість продукту, % w.b.**')
        st.line_chart(w38[['moisture_first_wb_pct', 'moisture_wb_pct', 'moisture_last_wb_pct']].rename(columns={'moisture_first_wb_pct': 'Перший шар', 'moisture_wb_pct': 'Середня', 'moisture_last_wb_pct': 'Останній шар'}))
        st.markdown('**Графік 37.2 — температури під час сушіння, °C**')
        st.line_chart(w38.loc[w38['fan_on'], ['air_in_c', 'air_out_c', 'grain_temp_c']].rename(columns={'air_in_c': 'Повітря перед продуктом', 'air_out_c': 'Повітря після продукту', 'grain_temp_c': 'Продукт'}))
        st.markdown('**Графік 38.1 — бак, °C**')
        st.line_chart(p38[['water_temp_c', 'pcm_temp_c']].rename(columns={'water_temp_c': 'Вода', 'pcm_temp_c': 'PCM'}))
        st.dataframe(pd.DataFrame([('Бак', s38['residual_tank_kwh'], 'кВт·год'), ('Камера: повітря й продукт', s38['residual_chamber_kwh'], 'кВт·год'), ('Огородження', s38['residual_wall_kwh'], 'кВт·год'),
            ('Шина постійного струму', s38['residual_electric_kwh'], 'кВт·год'), ('Вода', s38['residual_water_kg'], 'кг')], columns=['Баланс', 'Нев’язка', 'Одиниця']).style.format({'Нев’язка': '{:.2e}'}), hide_index=True)
        if s38['page_extrapolation_pct'] > 0:
            st.caption((f"RH повітря поза областю Page (20–60 %) протягом {s38['page_extrapolation_pct']:.0f} % часу сушіння." if MAT['key'] == 'wheat' else
                       f"Умови поза областю дослідів Midilli (40–80 °C, RH до 40 %, 0,5–2 м/с, 2–6 мм) протягом {s38['page_extrapolation_pct']:.0f} % часу сушіння."))
        stage30_csv('CSV: часовий ряд етапів 30–38', p38, 'stage38_coupled_profile.csv')
    for n30 in (35, 36, 37, 38):
        stage30_formulas_ui(n30)
    stage30_params_ui((35, 36))

with tab_equipment:
    st.subheader('Етап 39. ' + STAGE_TITLES[39])
    if not ready30:
        st.info('Спершу має бути виконано розрахунок у вкладці 25.')
    else:
        st.dataframe(st.session_state['stage39_equipment'], hide_index=True)
        st.markdown('**Перевірка здійсненності**')
        st.dataframe(st.session_state['stage39_checks'], hide_index=True)
        st.markdown('**Резерв за похмурої погоди**')
        st.dataframe(st.session_state['stage39_reserve'].round(2), hide_index=True)
        if st.session_state['stage39_reserve_pv']['pv_kw'] is None:
            st.warning('Навіть за ФЕМ 20 кВт ТЕН не забезпечує партію в похмурому сценарії.')
        if night30 == NIGHT_AUTONOMOUS:
            if d30.get('autonomous'):
                st.success(f"Сушарка автономна: АКБ {d30['bat_kwh']:g} кВт·год і ФЕМ {1000 * d30['pv_kwp']:.0f} Вт вистачає на автоматику й нічний режим навіть у похмуру погоду ({100 * params30['cloud']:.0f} % випромінювання), камера лишається вище точки роси протягом усього розрахунку (завантажень: {loads_count}).")
            else:
                st.warning('Автономність у похмуру погоду не досягнуто навіть за АКБ 5 кВт·год і ФЕМ 1 кВт: зміни нічний режим або його припущення (етап 36).')
        st.caption('ТЕН живиться лише від ФЕМ та АКБ. Останній рядок показує, яка потужність ФЕМ потрібна, щоб висушити партію без пауз за похмурої погоди.')
        stage30_csv('CSV: перелік обладнання', st.session_state['stage39_equipment'], 'stage39_equipment.csv')
    stage30_formulas_ui(39)
    stage30_params_ui((39,))

with tab_indicators:
    st.subheader('Етапи 40–41. Енергетичні показники та ексергія')
    if not ready30:
        st.info('Спершу має бути виконано розрахунок у вкладці 25.')
    else:
        st.markdown('#### Етап 40. ' + STAGE_TITLES[40])
        all40 = st.session_state['stage40_sources']
        st.markdown('**Графік 40.1 — частка кожного джерела у використаній енергії, %**')
        case40 = st.radio('Погода', list(all40['Сценарій'].unique()), horizontal=True, key='s40_case', help='Похмурі сценарії — ті самі, що на етапі 39.')
        src40 = all40[all40['Сценарій'] == case40]
        st.caption(f"Одна партія, бак {1000 * d30['tank']['tank_internal_volume_m3']:.0f} л. Частки для кількох партій поспіль — у вкладці 34, графік Ц.5: там інший бак і є нічне сушіння, тому частки інші.")
        st.altair_chart(stage40_sources_chart(src40))
        st.dataframe(src40.drop(columns=['Сценарій', 'Партію висушено']).round(2), hide_index=True)
        if src40['Партію висушено'].iloc[0] == 'НІ':
            st.warning('За цього сценарію партію не висушено: частки стосуються лише тієї енергії, яку вдалося використати.')
        if src40.loc[src40['Джерело'] == 'ТЕН', 'Енергія, кВт·год'].iloc[0] < 0.0005:
            st.caption('ТЕН у цьому сценарії не дав теплоти повітрю: він резервний, живиться лише від ФЕМ та АКБ і вмикається, коли бак холодніший за потрібний.')
        st.caption(f"Усього за весь розрахунковий ряд {src40['Енергія, кВт·год'].sum():.2f} кВт·год. «Колектор напряму» — теплота, яка пройшла крізь бак одразу в повітря; "
                   '«Вода бака» й «PCM бака» — раніше накопичена теплота колектора. Рекуператор не виробляє теплоту, а повертає її з відпрацьованого повітря. '
                   'Електроенергія — вентилятор, насоси й контролер; електроенергію ТЕН показано як теплоту, щоб не врахувати її двічі.')
        stage30_csv('CSV: частки джерел енергії', all40, 'stage40_energy_sources.csv')
        st.dataframe(st.session_state['stage40_table'].round(3), hide_index=True)
        st.caption('Показники з приміткою «за весь ряд» охоплюють і попередній заряд: колектор працює довше, ніж триває сушіння однієї партії.')
        st.markdown('#### Етап 41. ' + STAGE_TITLES[41])
        ov = st.session_state['stage41_overall']
        c = st.columns(3)
        c[0].metric('Ексергія сонячного випромінювання', f"{ov['solar_exergy_kwh']:.1f} кВт·год")
        c[1].metric('Ексергетичний ККД сушіння', f"{ov['drying_pct']:.1f} %")
        c[2].metric('Загальний ексергетичний ККД', f"{ov['overall_pct']:.3f} %")
        st.dataframe(st.session_state['stage41_table'].round(3), hide_index=True)
        st.bar_chart(st.session_state['stage41_table'].set_index('Елемент')[['Деструкція і втрати']], horizontal=True)
        st.caption(f"Нев’язка ексергетичного балансу установки: {ov['residual_kwh']:.1e} кВт·год.")
    stage30_formulas_ui(40)
    stage30_formulas_ui(41)

with tab_optimization:
    st.subheader('Етап 42. ' + STAGE_TITLES[42])
    c = st.columns(3)
    c[0].multiselect('Швидкість повітря, м/с', [0.15, 0.20, 0.25, 0.30, 0.35, 0.40, 0.50, 0.60, 0.80, 1.00], default=[0.15, 0.20, 0.25, 0.30, 0.40, 0.50], key='s42_v')
    t_opts = sorted({float(product['target_drying_temp_c']), *[float(x) for x in range(int(product['working_temp_min_c']), int(product['working_temp_max_c']) + 1, 5)]})
    c[1].multiselect('Температура сушіння, °C', t_opts, default=[float(product['target_drying_temp_c'])], key='s42_t')
    c[2].multiselect('Площа колектора, м²', [2, 3, 4, 6, 8, 10, 12, 15, 20], default=[4, 6, 8, 10, 12, 15], key='s42_a')
    c = st.columns(5)
    for i, (k, name, v0) in enumerate((('sec', 'Вага SEC', .35), ('hours', 'Вага тривалості', .15), ('area', 'Вага площі колектора', .25), ('tank_l', 'Вага об’єму бака', .25))):
        c[i].number_input(name, min_value=0.0, max_value=1.0, value=v0, step=0.05, key='s42_w_' + k, help='Припущення: ваги обирає дослідник.')
    c[4].number_input('Допустима різниця вологості шарів, % w.b.', min_value=0.1, max_value=10.0, value=2.0, step=0.1, key='s42_spread', help='Припущення. Для яблук 7 %: різницю між лотками вирівнюють витримкою сухих скибок у закритій тарі.')
    if 'stage42_table' in st.session_state:
        t42 = st.session_state['stage42_table']
        cols42 = {'v': 'v, м/с', 'tdry': 'T, °C', 'area': 'A колектора, м²', 'feasible': 'Теплоти досить', 'tank_l': 'Бак, л', 'mpcm': 'PCM, кг', 'hours': 'Сушіння, год', 'sec': 'SEC, кВт·год/кг',
                  'spread': 'Різниця шарів, % w.b.', 'fan_w': 'Вентилятор, Вт', 'uniform': 'Обмеження виконано', 'pareto': 'Парето', 'score': 'F'}
        show42 = t42.sort_values('score') if 'score' in t42 else t42
        st.dataframe(show42[[k for k in cols42 if k in show42]].rename(columns=cols42).round(3), hide_index=True)
        if 'stage42_best' in st.session_state:
            b42 = st.session_state['stage42_best']
            st.success(f"Найкращий варіант: v = {b42['v']:.2f} м/с, T = {b42['tdry']:.0f} °C, A = {b42['area']:.0f} м², бак {b42['tank_l']:.0f} л.")
        stage30_csv('CSV: варіанти оптимізації', t42, 'stage42_optimization.csv')
    if ready30:
        st.markdown('**Чутливість: те саме обладнання, один параметр змінено**')
        st.dataframe(st.session_state['stage42_sensitivity'].round(3), hide_index=True)
        n42 = st.number_input('Кількість розрахунків методом Монте-Карло', min_value=30, max_value=1000, value=200, step=10, key='s42_n')
        if st.button('Розрахувати невизначеність', key='s42_run'):
            bar42 = st.progress(0.0)
            smp42, sum42 = stage42_monte_carlo(base30, d30, int(n42), night=night30, progress=bar42.progress)
            bar42.empty()
            st.session_state['stage42_mc_samples'], st.session_state['stage42_mc_summary'] = smp42, sum42
        if 'stage42_mc_summary' in st.session_state:
            st.dataframe(st.session_state['stage42_mc_summary'].round(3), hide_index=True)
        st.caption('Межі невизначеності прийнято як одне стандартне відхилення; вони є припущеннями до появи паспортів і дослідів.')
    stage30_formulas_ui(42)

with tab_validation:
    st.subheader('Етапи 43–45. Експеримент, верифікація та валідація')
    st.info('Дослідні дані вносить користувач. Програма їх не створює: доки файли не завантажено, валідація не виконана.')
    st.markdown('#### Етап 43. ' + STAGE_TITLES[43])
    st.dataframe(pd.DataFrame(STAGE43_PROGRAM, columns=['Компонент', 'Що вимірювати', 'Що уточнюється в моделі']), hide_index=True)
    c1, c2 = st.columns(2)
    fits43 = []
    for col43, name43, cols43, fit43 in ((c1, 'Колектор', ['G', 'Tm', 'Ta', 'q'], stage43_fit_collector), (c2, f"Кінетика {MAT['model']}", ['t_min', 'MR'], stage43_fit_page if MAT['key'] == 'wheat' else stage43_fit_midilli)):
        col43.download_button(f'Шаблон CSV: {name43}', data=(','.join(cols43) + '\n').encode('utf-8-sig'), file_name=f"stage43_{'collector' if 'G' in cols43 else 'page'}_template.csv", mime='text/csv', key='tpl43_' + name43)
        up43 = col43.file_uploader(f'Дані досліду: {name43}', type='csv', key='up43_' + name43)
        if up43 is not None:
            try:
                res43 = fit43(pd.read_csv(up43))
                fits43 += [{'Дослід': name43, 'Величина': k, 'Значення': v} for k, v in res43.items()]
            except (ValueError, KeyError) as exc43:
                col43.error(f'Файл не підходить: {exc43}')
    if fits43:
        st.session_state['stage43_fits'] = pd.DataFrame(fits43)
        st.dataframe(st.session_state['stage43_fits'], hide_index=True)
        st.caption('Отримані коефіцієнти колектора внеси на етапі 25; параметри кінетики порівняй з моделлю етапу 12.')
    else:
        st.session_state.pop('stage43_fits', None)
    stage30_formulas_ui(43)
    st.markdown('#### Етап 44. ' + STAGE_TITLES[44])
    st.markdown('Шаблон містить моменти часу моделі; незаповнені стовпці пропускаються. Час — місцевий.')
    if ready30:
        st.download_button('Шаблон CSV інтегрального досліду', data=stage44_template(p38).to_csv(index=False).encode('utf-8-sig'), file_name='stage44_experiment_template.csv', mime='text/csv', key='tpl44')
        up44 = st.file_uploader('Дані інтегрального досліду', type='csv', key='up44')
        st.markdown('#### Етап 45. ' + STAGE_TITLES[45])
        if up44 is None:
            for k in ('stage45_metrics', 'stage45_joined'):
                st.session_state.pop(k, None)
            st.warning('Валідацію не виконано: дослідних даних немає.')
        else:
            try:
                met45, join45 = stage45_compare(p38, pd.read_csv(up44))
                st.session_state['stage45_metrics'], st.session_state['stage45_joined'] = met45, join45
                st.dataframe(met45.round(3), hide_index=True)
                for name45 in met45['Величина']:
                    st.markdown(f'**{name45}**')
                    st.line_chart(join45[[name45 + ' — дослід', name45 + ' — модель']])
            except (ValueError, KeyError) as exc45:
                st.error(f'Файл не підходить: {exc45}')
        st.markdown('**Верифікація: вплив кроку інтегрування**')
        st.dataframe(st.session_state['stage45_verification'].round(4), hide_index=True)
        st.dataframe(st.session_state['stage45_step'].round(3), hide_index=True)
        if abs(d30['v'] - base30['v']) < 1e-9 and abs(d30['tdry'] - base30['tdry']) < 1e-9:
            st.markdown('**Верифікація: порівняння зі зональною моделлю етапу 15**')
            st.session_state['stage45_cross'] = stage45_cross_check(p38, st.session_state)
            st.dataframe(st.session_state['stage45_cross'].round(2))
            st.caption('Етап 15 зупиняє кожну зону на кінцевій вологості, етап 38 — партію за середньою. Тому наприкінці сушіння криві розходяться.')
        else:
            st.caption('Порівняння з етапом 15 з’явиться, коли швидкість і температура на етапі 14 збігатимуться з підібраними.')
    stage30_formulas_ui(45)

with tab_final:
    st.subheader('Етап 46. ' + STAGE_TITLES[46])
    if not ready30:
        st.info('Спершу має бути виконано розрахунок у вкладці 25.')
    else:
        st.dataframe(st.session_state['stage46_summary_table'], hide_index=True)
        bad46 = st.session_state['stage39_checks'].query("Виконано == 'НІ'")
        if len(bad46):
            st.warning('Не виконано: ' + '; '.join(bad46['Перевірка'] + ' (' + bad46['Значення'] + ')') + '.')
        st.caption('Результат розрахунковий. Він спирається на припущення етапів 26–42 і до дослідів етапів 43–45 не є валідованим.')
        stage30_csv('CSV: підсумок', st.session_state['stage46_summary_table'], 'stage46_summary.csv')

with tab_export:
    st.subheader('Експорт усіх результатів')
    st.caption('Архів є знімком поточної сесії. Розрахунки не повторюються, пропуски не замінюються нулями.')
    if st.button('Сформувати ZIP із результатами всієї моделі', type='primary', key='export_build'):
        with st.spinner('Формування архіву…'):
            snapshot = {str(k): v for k, v in st.session_state.items() if not str(k).startswith(('export_', 'dl_', 'tpl4', 'up4', 'FormSubmitter'))}
            st.session_state['export_zip_bytes'] = build_export_zip(snapshot)
    if 'export_zip_bytes' in st.session_state:
        st.download_button('Завантажити Solar_Dryer_All_Results.zip', data=st.session_state['export_zip_bytes'], file_name='Solar_Dryer_All_Results.zip', mime='application/zip', key='export_download')

with tab_cycle:
    st.subheader('Цикл завантажень: як сушарка працює вдень і вночі')
    st.caption('Суху партію вивантажують, свіжу завантажують, доки не висохне задана у вкладці 2 кількість завантажень. Удень колектор сушить і гріє бак, уночі теплоту дає бак.')
    if not ready30:
        st.info('Спершу має бути виконано розрахунок у вкладці 25.')
    else:
        loads_ui()
        if st.button('Розрахувати цикл і порівняти варіанти', type='primary', key='cycle_run_btn'):
            try:
                with st.spinner('Розрахунок п’яти варіантів…'):
                    more47 = loads_weather(base30, latitude, longitude, day_start_time, day_end_time)
                    table47, cases47 = cycle_compare(base30, d30, more47, reload_hours, loads_count, night=night30)
                    st.session_state.update({'cycle_table': table47, 'cycle_cases': cases47, 'cycle_reload': {'hours': reload_hours}})
            except RuntimeError as exc47:
                st.error(str(exc47))
        if 'cycle_table' in st.session_state:
            st.dataframe(st.session_state['cycle_table'].round(1), hide_index=True)
            names47 = list(st.session_state['cycle_cases'])
            pick47 = st.selectbox('Показати варіант', names47, index=0 if night30 == NIGHT_AUTONOMOUS else min(3, len(names47) - 1), key='cycle_pick')
            case47 = st.session_state['cycle_cases'][pick47]
            prof47, sum47 = case47['profile'], case47['summary']
            st.info(cycle_night_text(prof47, sum47, base30))
            charts47 = cycle_charts(prof47, case47['design'], base30, sum47)
            for key47, title47 in (('moisture', 'Графік Ц.1 — вологість продукту: кожен спад — одна партія'), ('heat', 'Графік Ц.2 — звідки теплота для сушіння'),
                                   ('tank', 'Графік Ц.3 — температура бака'), ('battery', 'Графік Ц.4 — заряд АКБ')):
                st.markdown(f'**{title47}**')
                st.altair_chart(charts47[key47])
            st.caption('Сірим показано нічний режим.')
            src47 = stage40_sources(sum47)
            st.session_state['cycle_sources'] = src47
            st.markdown('**Графік Ц.5 — частка кожного джерела у використаній енергії за весь цикл, %**')
            st.altair_chart(stage40_sources_chart(src47))
            st.dataframe(src47.round(2), hide_index=True)
            st.caption(f"Варіант «{pick47}», усього {src47['Енергія, кВт·год'].sum():.2f} кВт·год (формули 40.5–40.6). На відміну від графіка Ц.2, тут є рекуператор та електроенергія. "
                       'Графік 40.1 у вкладці 29 показує лише одну партію.')
            batch47 = cycle_batches(prof47, sum47)
            st.session_state['cycle_batches'], st.session_state['cycle_profile'] = batch47, prof47
            st.markdown('**Партії**')
            st.dataframe(batch47.round(2), hide_index=True)
            st.caption('АКБ покриває одну ніч, а ФЕМ виробляють не менше, ніж споживає сушарка, за розрахункової погоди етапу 39; решту пораховано за фактичною. Новий продукт має зовнішню температуру. '
                       'Розрахунок закінчується, коли висохло останнє завантаження. '
                       f"{'RH повітря поза межами формули Page (20–60 %)' if MAT['key'] == 'wheat' else 'Умови поза областю дослідів Midilli'} — {sum47['page_extrapolation_pct']:.0f} % часу сушіння. "
                       'Кількість завантажень змінюють у вкладці 2.')
            c = st.columns(3)
            with c[0]:
                stage30_csv('CSV: порівняння варіантів', st.session_state['cycle_table'], 'cycle_compare.csv')
            with c[1]:
                stage30_csv('CSV: партії', batch47, 'cycle_batches.csv')
            with c[2]:
                stage30_csv('CSV: часовий ряд', prof47, 'cycle_profile.csv')
            stage30_csv('CSV: частки джерел енергії за цикл', src47, 'cycle_energy_sources.csv')
        season_ui(base30, d30, night30, night_dry30, finger30)
