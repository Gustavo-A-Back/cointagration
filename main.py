import requests
import sqlite3
from datetime import datetime
import numpy as np
from sklearn.linear_model import LinearRegression
from statsmodels.tsa.stattools import adfuller
from statsmodels.tsa.stattools import coint
import itertools
import time
import pandas as pd

BINANCE_FUTURES_EXCHANGE_INFO = "https://fapi.binance.com/fapi/v1/exchangeInfo"

BINANCE_FUTURES_KLINES = "https://fapi.binance.com/fapi/v1/klines"



#1 busca pares válidos
def fetch_binance_futures_pairs(
    quote_asset: str = "USDT",
    contract_type: str = "PERPETUAL",
    only_trading: bool = True
) -> list[str]:

    resp = requests.get(BINANCE_FUTURES_EXCHANGE_INFO, timeout=10)
    resp.raise_for_status()

    data = resp.json()
    symbols = data.get("symbols", [])

    pairs = []

    for s in symbols:
        if s.get("quoteAsset") != quote_asset:
            continue

        if s.get("contractType") != contract_type:
            continue

        if only_trading and s.get("status") != "TRADING":
            continue

        pairs.append(s["symbol"])

    return pairs



#2 a partir dos pares válidos, busca 200 dias de dados de fechamento diário
def fetch_and_store_daily_closes(
    symbols: list[str],
    db_path: str = "research.db",
    lookback_days: int = 200
):

    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    # Cria tabela se não existir
    cur.execute("""
        CREATE TABLE IF NOT EXISTS futures_daily_close (
            symbol TEXT NOT NULL,
            date   TEXT NOT NULL,
            close  REAL NOT NULL,
            PRIMARY KEY (symbol, date)
        )
    """)
    conn.commit()

    for symbol in symbols:
        try:
            params = {
                "symbol": symbol,
                "interval": "1d",
                "limit": lookback_days
            }

            resp = requests.get(BINANCE_FUTURES_KLINES, params=params, timeout=10)
            resp.raise_for_status()

            klines = resp.json()

            rows = []
            for k in klines:
                date_utc = datetime.utcfromtimestamp(k[0] / 1000).strftime("%Y-%m-%d")
                close_price = float(k[4])

                rows.append((symbol, date_utc, close_price))

            cur.executemany("""
                INSERT INTO futures_daily_close (symbol, date, close)
                VALUES (?, ?, ?)
                ON CONFLICT(symbol, date)
                DO UPDATE SET close = excluded.close
            """, rows)

            conn.commit()

        except Exception as e:
            print(f"[ERRO] {symbol}: {e}")

    conn.close()


#3 a partir dos dados diários, organiza os dados para obter apenas pares com mínimo observável
def load_price_matrix(
    db_path: str = "research.db",
    min_obs: int = 180
) -> pd.DataFrame:
    """
    Carrega preços diários do SQLite e retorna
    matriz de preços alinhada (date x symbol).
    """

    conn = sqlite3.connect(db_path)

    df = pd.read_sql("""
        SELECT date, symbol, close
        FROM futures_daily_close
    """, conn)

    conn.close()

    # pivot: rows = date, cols = symbol
    price_matrix = df.pivot(index="date", columns="symbol", values="close")

    # ordena por data
    price_matrix = price_matrix.sort_index()

    # remove ativos com poucos dados
    valid_symbols = price_matrix.count()
    valid_symbols = valid_symbols[valid_symbols >= min_obs].index

    price_matrix = price_matrix[valid_symbols]

    # remove datas com NaN (alinhamento estrito)
    price_matrix = price_matrix.dropna()

    return price_matrix



#4 gera o resíduo entre os pares
def compute_residuals(
    series_y: pd.Series,
    series_x: pd.Series
) -> dict:

    X = series_x.values.reshape(-1, 1)
    y = series_y.values

    model = LinearRegression()
    model.fit(X, y)

    beta = model.coef_[0]
    intercept = model.intercept_

    residuals = y - (beta * series_x + intercept)

    return {
        "beta": beta,
        "intercept": intercept,
        "residuals": pd.Series(residuals, index=series_y.index)
    }


#5 define se o resíduo é estacionário
def engle_granger_filter(
    series_y: pd.Series,
    series_x: pd.Series,
    significance: float = 0.10
) -> dict:
    """
    Teste de Engle-Granger.
    Usado como filtro inicial de cointegração.
    """

    score, pvalue, _ = coint(series_y, series_x)

    return {
        "coint_stat": score,
        "pvalue": pvalue,
        "is_cointegrated": pvalue < significance
    }




#6 define se os pares são cointegrados ou não
def adf_test_residuals(
    residuals: pd.Series,
    significance: float = 0.05
) -> dict:
    """
    Teste ADF aplicado no resíduo da regressão.
    Confirmação definitiva da cointegração.
    """

    result = adfuller(residuals)

    adf_stat = result[0]
    pvalue = result[1]
    crit_values = result[4]

    return {
        "adf_stat": adf_stat,
        "pvalue": pvalue,
        "critical_values": crit_values,
        "is_stationary": pvalue < significance
    }

#roda as funções para cointegração
def run_cointegration_pipeline(
    db_path: str = "research.db",
    min_obs: int = 180,
    eg_significance: float = 0.10,
    adf_significance: float = 0.05
):
    price_matrix = load_price_matrix(db_path, min_obs)
    symbols = price_matrix.columns.tolist()

    total_pairs = (len(symbols) * (len(symbols) - 1)) // 2
    print(f"\n🔍 Iniciando pipeline de cointegração")
    print(f"Ativos: {len(symbols)} | Pares a testar: {total_pairs}\n")

    tested = 0
    passed_eg = 0
    passed_adf = 0

    results = []

    start_time = time.time()

    for sym_y, sym_x in itertools.combinations(symbols, 2):
        tested += 1
        progress = (tested / total_pairs) * 100

        print(
            f"[{tested}/{total_pairs} | {progress:.2f}%] "
            f"Testando {sym_y} x {sym_x}...",
            end=" ",
            flush=True
        )

        y = price_matrix[sym_y]
        x = price_matrix[sym_x]

        # Engle-Granger
        eg = engle_granger_filter(y, x, eg_significance)
        if not eg["is_cointegrated"]:
            print("❌ EG")
            continue

        passed_eg += 1
        print("✔ EG", end=" ", flush=True)

        # Regressão
        reg = compute_residuals(y, x)

        # ADF no resíduo
        adf = adf_test_residuals(reg["residuals"], adf_significance)
        if not adf["is_stationary"]:
            print("❌ ADF")
            continue

        passed_adf += 1
        print("✔ ADF ⭐")

        results.append({
            "symbol_y": sym_y,
            "symbol_x": sym_x,
            "beta": reg["beta"],
            "eg_pvalue": eg["pvalue"],
            "adf_pvalue": adf["pvalue"]
        })

    elapsed = time.time() - start_time

    print("\n📊 Resumo final")
    print(f"Total testados: {tested}")
    print(f"Passaram Engle-Granger: {passed_eg}")
    print(f"Passaram ADF: {passed_adf}")
    print(f"Tempo total: {elapsed:.1f}s")

    return results


FILTERS_WINNER = {
    "beta_min": 0.5,
    "beta_max": 2.5,
    "half_life_max": 20,
    "eg_pvalue_max": 0.01,
    "adf_pvalue_max": 0.01
}

#calcula a meia vida do spread
def compute_half_life(spread: pd.Series) -> float:

    spread = spread.dropna()

    lagged = spread.shift(1).iloc[1:]
    delta = spread.diff().iloc[1:]

    X = lagged.values.reshape(-1, 1)
    y = delta.values

    model = LinearRegression()
    model.fit(X, y)

    lambda_ = model.coef_[0]

    if lambda_ >= 0:
        return np.inf  # não reverte à média

    half_life = -np.log(2) / lambda_
    return half_life

#filtra os pares
def filter_and_enrich_pairs(
    results: list[dict],
    price_matrix: pd.DataFrame,
    filters: dict
) -> pd.DataFrame:

    enriched = []

    for r in results:
        beta = abs(r["beta"])

        if not (filters["beta_min"] <= beta <= filters["beta_max"]):
            continue

        y = price_matrix[r["symbol_y"]]
        x = price_matrix[r["symbol_x"]]

        reg = compute_residuals(y, x)
        spread = reg["residuals"]

        half_life = compute_half_life(spread)

        if half_life > filters["half_life_max"]:
            continue

        if r["eg_pvalue"] > filters["eg_pvalue_max"]:
            continue

        if r["adf_pvalue"] > filters["adf_pvalue_max"]:
            continue

        enriched.append({
            **r,
            "half_life": half_life
        })

    return pd.DataFrame(enriched)


#aplica um ranking de pares
def rank_pairs(
    df: pd.DataFrame,
    db_path: str = "research.db",
    table_name: str = "cointegrated_pairs"
) -> pd.DataFrame:
    """
    Calcula score, gera ranking e salva pares cointegrados no SQLite.
    """

    if df.empty:
        print("⚠️ Nenhum par válido para salvar.")
        return df

    df = df.copy()

    # 1️⃣ score
    df["score"] = (1 / df["half_life"]) * (1 / df["adf_pvalue"])

    # 2️⃣ ranking
    df = df.sort_values("score", ascending=False).reset_index(drop=True)
    df["rank"] = df.index + 1

    df["last_update"] = datetime.utcnow().isoformat()

    # 3️⃣ salvar no SQLite
    conn = sqlite3.connect(db_path)
    cur = conn.cursor()

    cur.execute(f"""
        CREATE TABLE IF NOT EXISTS {table_name} (
            symbol_y TEXT NOT NULL,
            symbol_x TEXT NOT NULL,
            beta REAL,
            half_life REAL,
            eg_pvalue REAL,
            adf_pvalue REAL,
            score REAL,
            rank INTEGER,
            last_update TEXT,
            PRIMARY KEY (symbol_y, symbol_x)
        )
    """)

    rows = df[
        [
            "symbol_y",
            "symbol_x",
            "beta",
            "half_life",
            "eg_pvalue",
            "adf_pvalue",
            "score",
            "rank",
            "last_update"
        ]
    ].values.tolist()

    cur.executemany(f"""
        INSERT INTO {table_name} (
            symbol_y, symbol_x, beta, half_life,
            eg_pvalue, adf_pvalue, score, rank, last_update
        )
        VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
        ON CONFLICT(symbol_y, symbol_x)
        DO UPDATE SET
            beta        = excluded.beta,
            half_life   = excluded.half_life,
            eg_pvalue   = excluded.eg_pvalue,
            adf_pvalue  = excluded.adf_pvalue,
            score       = excluded.score,
            rank        = excluded.rank,
            last_update = excluded.last_update
    """, rows)

    conn.commit()
    conn.close()

    print(f"💾 {len(df)} pares salvos em '{table_name}'")

    return df


# resultados brutos (do teu pipeline)
raw_results = run_cointegration_pipeline()

# carregar matriz de preços
price_matrix = load_price_matrix()

filtered = filter_and_enrich_pairs(
    raw_results,
    price_matrix,
    FILTERS_WINNER
)

ranked = rank_pairs(filtered)

print(ranked.head(10))