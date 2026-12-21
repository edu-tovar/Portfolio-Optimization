import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf
from scipy.optimize import minimize

# Activos de mi cartera personal con precio de mercado diario
ACTIVOS = {
    "SXR8.DE": "S&P 500",
    "EUNL.DE": "MSCI World",
    "LYXIB.MC": "IBEX 35",
    "SMSN.IL": "Samsung",
    "AMZN": "Amazon",
    "REP.MC": "Repsol",
    "OHLA.MC": "OHLA",
    "NXT.MC": "Nextil",
    "BTC-EUR": "Bitcoin",
    "ETH-EUR": "Ethereum",
}
EN_DOLARES = ["SMSN.IL", "AMZN"]  # se convierten a euros
CAMBIO = "EURUSD=X"               # dólares por euro

INICIO = "2018-01-01"  # Ethereum en Yahoo empieza a finales de 2017
FIN = "2026-12-19"     # no se incluye: el último dato es del 18

DIAS = 252       # días de mercado por año
RF = 0.02        # tipo libre de riesgo anual
VENTANA = 504    # días de entrenamiento (unos 2 años)
PASO = 63        # días que se mantienen los pesos (unos 3 meses)


def descargar_datos(intentos=3):
    """Precios de cierre ajustados, en euros, con una columna por activo."""
    tickers = list(ACTIVOS) + [CAMBIO]
    series = {}

    # Yahoo falla a veces: se reintentan solo los tickers que faltan
    for intento in range(intentos):
        faltan = [t for t in tickers if t not in series]
        if not faltan:
            break
        if intento > 0:
            time.sleep(5)
        cierre = yf.download(faltan, start=INICIO, end=FIN, auto_adjust=True)["Close"]
        for t in faltan:
            if t in cierre and cierre[t].notna().any():
                series[t] = cierre[t].dropna()

    if CAMBIO not in series:
        raise RuntimeError("No se ha podido descargar el cambio EUR/USD")
    perdidos = [t for t in ACTIVOS if t not in series]
    if perdidos:
        print("AVISO, tickers sin datos, descartados:", perdidos)

    data = pd.DataFrame(series).sort_index()
    cambio = data.pop(CAMBIO).ffill()
    for t in EN_DOLARES:
        if t in data:
            data[t] = data[t] / cambio

    data = data.rename(columns=ACTIVOS)
    print("\nPrimer dato de cada activo:")
    print(data.apply(lambda c: c.first_valid_index().date()).to_string())
    return data


def limpiar_datos(data):
    """
    Retornos diarios simples en los días con precio de todos los activos.
    Se usan simples y no logarítmicos porque el retorno de una cartera es la
    media ponderada de los retornos simples de sus activos.
    """
    return data.dropna().pct_change().dropna()


def estimar(retornos_activos):
    """Media y covarianza anualizadas."""
    return retornos_activos.mean() * DIAS, retornos_activos.cov() * DIAS


def sharpe(w, mu, Sigma, rf=RF):
    port_var = w @ Sigma @ w
    if port_var <= 0:
        return -1e12  # castigo numérico
    return (w @ mu - rf) / np.sqrt(port_var)


def optimizar(mu, Sigma, rf=RF):
    """Pesos long-only que maximizan el Sharpe y suman 1."""
    activos = mu.index
    mu, Sigma = mu.to_numpy(), Sigma.to_numpy()
    n = len(mu)

    result = minimize(
        fun=lambda w: -sharpe(w, mu, Sigma, rf),
        x0=np.ones(n) / n,
        method="SLSQP",
        bounds=[(0.0, 1.0)] * n,
        constraints={"type": "eq", "fun": lambda w: np.sum(w) - 1},
    )
    if not result.success:
        raise RuntimeError(f"Optimización fallida: {result.message}")

    w = np.clip(result.x, 0, 1)  # corrige negativos tipo -1e-9
    return pd.Series(w / w.sum(), index=activos)


def walk_forward(retornos_activos, ventana=VENTANA, paso=PASO):
    """
    Optimiza con los últimos `ventana` días y aplica esos pesos a los
    `paso` días siguientes, que la optimización no ha visto.
    Devuelve los retornos diarios fuera de muestra de ambas carteras.
    """
    if len(retornos_activos) <= ventana:
        raise ValueError("No hay datos suficientes para el walk-forward")

    tramos = []

    for i in range(ventana, len(retornos_activos), paso):
        w = optimizar(*estimar(retornos_activos.iloc[i - ventana:i]))
        test = retornos_activos.iloc[i:i + paso]
        tramos.append(pd.DataFrame({
            "Optimised": test @ w,
            "Equal weight": test.mean(axis=1),
        }))

    return pd.concat(tramos)


def resumen(retornos, rf=RF):
    """Métricas anualizadas de cada cartera."""
    valor = (1 + retornos).cumprod()
    maximo = valor.cummax().clip(lower=1)  # incluye el capital inicial
    media = retornos.mean() * DIAS
    vol = retornos.std() * np.sqrt(DIAS)
    return pd.DataFrame({
        "Return": media,
        "Volatility": vol,
        "Sharpe": (media - rf) / vol,
        "Max drawdown": (valor / maximo - 1).min(),
    })


def graficar(retornos, archivo="walk_forward.png"):
    valor = (1 + retornos).cumprod()
    ax = valor.plot(figsize=(9, 5), color=["#1f3864", "#c55a11"], linewidth=1.5)
    ax.set_title("Out-of-sample growth of €1 invested")
    ax.set_xlabel("")
    ax.set_ylabel("Portfolio value (€)")
    ax.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(archivo, dpi=150)
    plt.close()


if __name__ == "__main__":
    retornos_activos = limpiar_datos(descargar_datos())
    print(f"\nDías comunes: {len(retornos_activos)}, de {retornos_activos.index[0].date()} a {retornos_activos.index[-1].date()}")

    # 1. Dentro de muestra: se optimiza y se evalúa con los mismos datos
    mu, Sigma = estimar(retornos_activos)
    w_star = optimizar(mu, Sigma)
    w_equal = pd.Series(1 / len(mu), index=mu.index)

    print("\nPesos óptimos:")
    print(w_star.sort_values(ascending=False).round(3).to_string())
    print("\nIn-sample Sharpe")
    print(f"  Equal weight: {sharpe(w_equal, mu, Sigma):.2f}")
    print(f"  Optimised:    {sharpe(w_star, mu, Sigma):.2f}")

    # 2. Fuera de muestra
    retornos = walk_forward(retornos_activos)
    print(f"\nWalk-forward, {retornos.index[0].date()} a {retornos.index[-1].date()}")
    print(resumen(retornos).round(2).to_string())

    graficar(retornos)
    print("\nGráfica guardada en walk_forward.png")