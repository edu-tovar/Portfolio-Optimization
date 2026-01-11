import numpy as np
from scipy.optimize import minimize
import pandas as pd
import matplotlib.pyplot as plt
import yfinance as yf


def descargar_datos(tickers = ["CSPX.L", "SWDA.L", "BTC-USD", "ETH-USD", "0MKG.IL", "AMD", "REP.MC", "AMZN", "NVAX", "AAPL"], inicio = "2020-01-01", fin = "2025-09-20"):

    data = yf.download(tickers, start=inicio, end=fin)["Close"]
    
    print(data.columns)
    return data    
    
def limpiar_datos(data):
    data = (data.dropna())
    log_returns = np.log(data / data.shift(1))
    return log_returns.dropna()

def sharpe(w, mu, Sigma, rf):
    # 1. Calcula el retorno de cartera:
    port_ret = np.dot( mu, w)

    port_var = w @ Sigma @ w
    
    
    # Si por redondeos la varianza es <= 0, devolvemos un Sharpe muy malo
    if port_var <= 0:
        return -1e12  # castigo numérico

    port_vol = np.sqrt(port_var)  # volatilidad anual

    # Sharpe ratio
    sharpe_ratio = (port_ret - rf) / port_vol
    return sharpe_ratio

def neg_sharpe(w, mu, Sigma, rf=0.02):
    """
    Función objetivo para minimizar → negativo del Sharpe.
    """
    return -sharpe(w, mu, Sigma, rf)


if __name__ == "__main__":    

    datos = descargar_datos()

    log_returns = limpiar_datos(datos)

    media_diaria = log_returns.mean()
    var = log_returns.var()
    cov_diaria = log_returns.cov()

    dias = 252

    mu = media_diaria * dias
    sigma = cov_diaria * dias

    Rf = 0.02
    Num = len(mu)

    # Punto de partida: todos los activos con peso igual
    x0 = np.ones(Num) / Num

    # Restricción: suma de pesos = 1
    constraints = ({
        "type": "eq",
        "fun": lambda w: np.sum(w) - 1
    },)

# Bounds (long-only): 0 ≤ w ≤ 1 para cada activo
    bounds = tuple((0.0, 1.0) for _ in range(Num))


    result = minimize(
        fun=neg_sharpe,         # función objetivo
        x0=x0,                  # punto inicial
        args=(mu, sigma, 0.02), # pasamos mu, Sigma, rf
        method="SLSQP",
        bounds=bounds,
        constraints=constraints,
    )



    if result.success:
        w_star = result.x

        # Corrección de pequeños negativos tipo -1e-9
        w_star = np.clip(w_star, 0, 1)

        # Renormalizar para que sumen exactamente 1
        w_star = w_star / np.sum(w_star)

        print("Pesos óptimos:", w_star)
    else:
        print("Optimización fallida:", result.message)


    w_equal = np.ones(Num) / Num

    print("Sharpe equal weight:", sharpe(w_equal, mu, sigma, rf=0.02))
    print("Sharpe óptimo:", sharpe(w_star, mu, sigma, rf=0.02))