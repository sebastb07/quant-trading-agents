# Motor exportado desde el notebook; solo simulación local.
from pathlib import Path
from datetime import date, datetime
from io import StringIO
import json, math, time
import pandas as pd
import numpy as np
import MetaTrader5 as mt5
from openai import OpenAI

BASE = Path(__file__).resolve().parent
CARPETA_BOT = BASE / 'datos_bot'
ARCHIVO_ESTADO = CARPETA_BOT / 'estado_bot.json'
cliente = None
estado_bot = None

def display(obj):
    print(obj.to_string(index=False) if hasattr(obj, 'to_string') else str(obj))

SIMBOLO = 'XAUUSDm'

temporalidades = {'M1': 1, 'M5': 5, 'M15': 15, 'M30': 30, 'H1': 16385, 'H4': 16388, 'D1': 16408}

CONFIG_RIESGO = {'capital_inicial': 100.0,
 'riesgo_operacion': 0.01,
 'perdida_maxima_diaria': 0.03,
 'relacion_riesgo_beneficio': 2.0,
 'max_operaciones_simultaneas': 1,
 'max_operaciones_diarias': 3,
 'lotaje_maximo': 0.01,
 'max_margen_relativo': 0.2,
 'spread_maximo_precio': 0.5,
 'reserva_deslizamiento': 0.1,
 'modo': 'PAPER_TRADING',
 'ejecucion_real': False}

CONFIG_AUTONOMIA = {'intervalo_segundos': 1,
 'max_intentos_ia_diarios': 12,
 'duracion_prueba_minutos': 15,
 'max_intentos_por_sesion': 3}

INSTRUCCIONES_DECISION = ('\n'
 'Eres el motor experimental de análisis de\n'
 'AI Gold Trader para XAUUSD.\n'
 '\n'
 'Tu función es generar hipótesis para un\n'
 'simulador de paper trading.\n'
 '\n'
 'Evalúa:\n'
 '\n'
 '- Tendencia multitemporal.\n'
 '- Estructura SMC.\n'
 '- Momentum.\n'
 '- Volatilidad.\n'
 '- Soportes y resistencias candidatos.\n'
 '- Contradicciones entre temporalidades.\n'
 '- Spread y calidad de los datos.\n'
 '\n'
 'Clasifica la hipótesis como:\n'
 '\n'
 'BUY: hipótesis alcista para simulación.\n'
 'SELL: hipótesis bajista para simulación.\n'
 'WAIT: evidencia insuficiente o contradictoria.\n'
 '\n'
 'REGLAS:\n'
 '\n'
 '1. No inventes precios ni noticias.\n'
 '2. No inventes probabilidades de éxito.\n'
 '3. No fuerces una operación.\n'
 '4. Prioriza WAIT cuando exista incertidumbre.\n'
 '5. El Machine Learning no está validado.\n'
 '6. El backtesting previo presenta pérdidas.\n'
 '7. Explica los argumentos a favor y en contra.\n'
 '8. No determines lotajes ni límites monetarios.\n'
 '9. No generes órdenes para cuentas reales.\n'
 '10. Responde en español.\n'
 '11. Utiliza exclusivamente los datos recibidos.\n'
 '12. BUY y SELL son etiquetas experimentales,\n'
 '    no recomendaciones de inversión.\n')

ESQUEMA_DECISION = {'type': 'object',
 'properties': {'decision': {'type': 'string', 'enum': ['BUY', 'SELL', 'WAIT']},
                'contexto': {'type': 'string'},
                'argumentos_favor': {'type': 'array', 'items': {'type': 'string'}},
                'argumentos_contra': {'type': 'array', 'items': {'type': 'string'}},
                'justificacion': {'type': 'string'},
                'incertidumbre': {'type': 'string', 'enum': ['BAJA', 'MEDIA', 'ALTA']}},
 'required': ['decision',
              'contexto',
              'argumentos_favor',
              'argumentos_contra',
              'justificacion',
              'incertidumbre'],
 'additionalProperties': False}

MODELO_IA = 'gpt-4.1-mini'

df_backtesting = pd.read_json(StringIO('[{"Umbral":0.5,"Operaciones":3958,"Win Rate (%)":49.0651844366,"Beneficio bruto":7245.7560000003,"P\\u00e9rdida bruta":8225.3319999998,"Resultado neto":-979.5759999995,"Expectativa":-0.2474926731,"Profit Factor":0.8809074211,"Drawdown m\\u00e1ximo":1009.1599999995},{"Umbral":0.55,"Operaciones":1267,"Win Rate (%)":49.8816101026,"Beneficio bruto":2460.3200000001,"P\\u00e9rdida bruta":2613.6239999999,"Resultado neto":-153.3039999999,"Expectativa":-0.1209976322,"Profit Factor":0.9413442791,"Drawdown m\\u00e1ximo":232.3059999998},{"Umbral":0.6,"Operaciones":260,"Win Rate (%)":49.6153846154,"Beneficio bruto":684.265,"P\\u00e9rdida bruta":717.293,"Resultado neto":-33.028,"Expectativa":-0.1270307692,"Profit Factor":0.9539546601,"Drawdown m\\u00e1ximo":116.123}]'), orient="records")

def calcular_indicadores(df):

    df = df.copy()

    # 1. Medias móviles exponenciales
    for periodo in [9, 21, 50, 200]:

        df[f"EMA_{periodo}"] = (
            df["close"]
            .ewm(span=periodo, adjust=False,
                 min_periods=periodo)
            .mean()
        )

    # 2. RSI
    delta = df["close"].diff()

    ganancias = delta.clip(lower=0)
    perdidas = -delta.clip(upper=0)

    ganancia_media = ganancias.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    perdida_media = perdidas.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    rs = ganancia_media / perdida_media

    df["RSI"] = 100 - (100 / (1 + rs))

    df.loc[
        (ganancia_media == 0) & (perdida_media == 0),
        "RSI"
    ] = 50

    # 3. MACD
    ema12 = df["close"].ewm(
        span=12, adjust=False, min_periods=12
    ).mean()

    ema26 = df["close"].ewm(
        span=26, adjust=False, min_periods=26
    ).mean()

    df["MACD"] = ema12 - ema26

    df["MACD_SIGNAL"] = df["MACD"].ewm(
        span=9, adjust=False, min_periods=9
    ).mean()

    df["MACD_HIST"] = df["MACD"] - df["MACD_SIGNAL"]

    # 4. ATR: volatilidad
    rango = pd.concat([
        df["high"] - df["low"],
        (df["high"] - df["close"].shift(1)).abs(),
        (df["low"] - df["close"].shift(1)).abs()
    ], axis=1).max(axis=1)

    df["ATR"] = rango.ewm(
        alpha=1/14, adjust=False, min_periods=14
    ).mean()

    df["ATR_PCT"] = df["ATR"] / df["close"] * 100

    # 5. Bandas de Bollinger
    df["BB_MEDIA"] = df["close"].rolling(20).mean()

    desviacion = df["close"].rolling(20).std(ddof=0)

    df["BB_SUPERIOR"] = df["BB_MEDIA"] + 2 * desviacion
    df["BB_INFERIOR"] = df["BB_MEDIA"] - 2 * desviacion

    # 6. Soportes y resistencias preliminares
    df["SOPORTE"] = df["low"].shift(1).rolling(20).min()

    df["RESISTENCIA"] = df["high"].shift(1).rolling(20).max()

    # 7. Actividad relativa del mercado
    volumen_medio = (
        df["tick_volume"].shift(1).rolling(20).mean()
    )

    df["VOLUMEN_RELATIVO"] = (
        df["tick_volume"] / volumen_medio.replace(0, np.nan)
    )

    # 8. Retornos porcentuales
    df["RETORNO_1"] = df["close"].pct_change() * 100

    df["RETORNO_5"] = df["close"].pct_change(5) * 100

    # 9. Anatomía de las velas
    df["CUERPO"] = (df["close"] - df["open"]).abs()

    df["MECHA_SUPERIOR"] = (
        df["high"] - df[["open", "close"]].max(axis=1)
    )

    df["MECHA_INFERIOR"] = (
        df[["open", "close"]].min(axis=1) - df["low"]
    )

    df["RANGO_VELA"] = df["high"] - df["low"]

    return df

def analizar_temporalidad(df):

    ultima = df.iloc[-1]

    precio = ultima["close"]

    # Tendencia según medias móviles
    if precio > ultima["EMA_50"] > ultima["EMA_200"]:
        tendencia = "ALCISTA"

    elif precio < ultima["EMA_50"] < ultima["EMA_200"]:
        tendencia = "BAJISTA"

    else:
        tendencia = "INDEFINIDA / MIXTA"

    # Interpretación del RSI
    if ultima["RSI"] >= 70:
        rsi_estado = "Sobrecompra"

    elif ultima["RSI"] <= 30:
        rsi_estado = "Sobreventa"

    else:
        rsi_estado = "Neutral"

    # Momentum
    if ultima["MACD_HIST"] > 0:
        momentum = "Positivo"

    elif ultima["MACD_HIST"] < 0:
        momentum = "Negativo"

    else:
        momentum = "Neutral"

    # Volatilidad relativa
    atr_promedio = (
        df["ATR"].shift(1).rolling(50).mean().iloc[-1]
    )

    if ultima["ATR"] > atr_promedio * 1.3:
        volatilidad = "ALTA"

    elif ultima["ATR"] < atr_promedio * 0.7:
        volatilidad = "BAJA"

    else:
        volatilidad = "NORMAL"

    return {
        "Precio": round(precio, 3),
        "Tendencia": tendencia,
        "RSI": round(ultima["RSI"], 2),
        "Estado RSI": rsi_estado,
        "Momentum": momentum,
        "ATR": round(ultima["ATR"], 3),
        "Volatilidad": volatilidad,
        "Soporte": round(ultima["SOPORTE"], 3),
        "Resistencia": round(ultima["RESISTENCIA"], 3),
        "Volumen relativo": round(
            ultima["VOLUMEN_RELATIVO"], 2
        )
    }

def detectar_estructura(df, ventana=3):

    df = df.copy().reset_index(drop=True)

    df["SWING_HIGH"] = np.nan
    df["SWING_LOW"] = np.nan

    df["TIPO_HIGH"] = ""
    df["TIPO_LOW"] = ""
    df["EVENTO"] = ""
    df["ESTRUCTURA"] = "INDEFINIDA"

    df["NIVEL_HIGH"] = np.nan
    df["NIVEL_LOW"] = np.nan

    df["LIQUIDEZ_ALTA"] = False
    df["LIQUIDEZ_BAJA"] = False

    ultimo_high = None
    ultimo_low = None

    high_roto = False
    low_roto = False

    estructura = "INDEFINIDA"

    for i in range(len(df)):

        # Confirmar pivotes usando velas ya cerradas
        if i >= ventana * 2:

            p = i - ventana

            bloque = df.iloc[
                p-ventana:p+ventana+1
            ]

            high = df.loc[p, "high"]
            low = df.loc[p, "low"]

            # Swing High
            if (
                high == bloque["high"].max()
                and (bloque["high"] == high).sum() == 1
            ):

                df.loc[i, "SWING_HIGH"] = high

                if ultimo_high is not None:

                    df.loc[i, "TIPO_HIGH"] = (
                        "HH" if high > ultimo_high
                        else "LH" if high < ultimo_high
                        else "EH"
                    )

                ultimo_high = high
                high_roto = False

            # Swing Low
            if (
                low == bloque["low"].min()
                and (bloque["low"] == low).sum() == 1
            ):

                df.loc[i, "SWING_LOW"] = low

                if ultimo_low is not None:

                    df.loc[i, "TIPO_LOW"] = (
                        "HL" if low > ultimo_low
                        else "LL" if low < ultimo_low
                        else "EL"
                    )

                ultimo_low = low
                low_roto = False

        cierre = df.loc[i, "close"]

        if ultimo_high is not None:

            df.loc[i, "NIVEL_HIGH"] = ultimo_high

            # Barrido de liquidez superior
            if (
                not high_roto
                and df.loc[i, "high"] > ultimo_high
                and cierre <= ultimo_high
            ):
                df.loc[i, "LIQUIDEZ_ALTA"] = True

        if ultimo_low is not None:

            df.loc[i, "NIVEL_LOW"] = ultimo_low

            # Barrido de liquidez inferior
            if (
                not low_roto
                and df.loc[i, "low"] < ultimo_low
                and cierre >= ultimo_low
            ):
                df.loc[i, "LIQUIDEZ_BAJA"] = True

        # Ruptura alcista
        if (
            ultimo_high is not None
            and not high_roto
            and cierre > ultimo_high
        ):

            df.loc[i, "EVENTO"] = (
                "CHoCH ALCISTA"
                if estructura == "BAJISTA"
                else "BOS ALCISTA"
                if estructura == "ALCISTA"
                else "RUPTURA ALCISTA INICIAL"
            )

            estructura = "ALCISTA"
            high_roto = True

        # Ruptura bajista
        elif (
            ultimo_low is not None
            and not low_roto
            and cierre < ultimo_low
        ):

            df.loc[i, "EVENTO"] = (
                "CHoCH BAJISTA"
                if estructura == "ALCISTA"
                else "BOS BAJISTA"
                if estructura == "BAJISTA"
                else "RUPTURA BAJISTA INICIAL"
            )

            estructura = "BAJISTA"
            low_roto = True

        df.loc[i, "ESTRUCTURA"] = estructura

    return df

def detectar_zonas(df):

    df = df.copy()

    df["FVG"] = ""
    df["FVG_INFERIOR"] = np.nan
    df["FVG_SUPERIOR"] = np.nan
    df["FVG_TAMANO"] = np.nan

    df["ORDER_BLOCK"] = ""
    df["OB_INFERIOR"] = np.nan
    df["OB_SUPERIOR"] = np.nan

    for i in range(2, len(df)):

        vela1 = df.iloc[i-2]
        vela3 = df.iloc[i]

        # Fair Value Gap alcista
        if vela3["low"] > vela1["high"]:

            df.loc[i, "FVG"] = "ALCISTA"

            df.loc[i, "FVG_INFERIOR"] = vela1["high"]
            df.loc[i, "FVG_SUPERIOR"] = vela3["low"]

        # Fair Value Gap bajista
        elif vela3["high"] < vela1["low"]:

            df.loc[i, "FVG"] = "BAJISTA"

            df.loc[i, "FVG_INFERIOR"] = vela3["high"]
            df.loc[i, "FVG_SUPERIOR"] = vela1["low"]

        # Order Blocks candidatos
        evento = df.loc[i, "EVENTO"]

        if evento != "":

            # Buscar hasta 10 velas anteriores
            for j in range(i-1, max(-1, i-11), -1):

                vela = df.iloc[j]

                if (
                    "ALCISTA" in evento
                    and vela["close"] < vela["open"]
                ):

                    df.loc[i, "ORDER_BLOCK"] = "ALCISTA"
                    df.loc[i, "OB_INFERIOR"] = vela["low"]
                    df.loc[i, "OB_SUPERIOR"] = vela["high"]

                    break

                elif (
                    "BAJISTA" in evento
                    and vela["close"] > vela["open"]
                ):

                    df.loc[i, "ORDER_BLOCK"] = "BAJISTA"
                    df.loc[i, "OB_INFERIOR"] = vela["low"]
                    df.loc[i, "OB_SUPERIOR"] = vela["high"]

                    break

    df["FVG_TAMANO"] = (
        df["FVG_SUPERIOR"] - df["FVG_INFERIOR"]
    )

    return df

def convertir_json(df):

    return json.loads(
        df.to_json(
            orient="records",
            date_format="iso",
            double_precision=6
        )
    )

def actualizar_mercado(n_velas=800):

    terminal = mt5.terminal_info()
    cuenta = mt5.account_info()

    if terminal is None or not terminal.connected:
        raise RuntimeError("MT5 desconectado")

    if cuenta is None:
        raise RuntimeError("No hay cuenta conectada")

    if cuenta.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise RuntimeError("Solo se permite cuenta DEMO")

    if not mt5.symbol_select(SIMBOLO, True):
        raise RuntimeError("Instrumento no disponible")

    nuevos_datos = {}

    for tf, timeframe in temporalidades.items():

        velas = mt5.copy_rates_from_pos(
            SIMBOLO,
            timeframe,
            1,
            n_velas
        )

        if velas is None or len(velas) < 600:
            raise RuntimeError(
                f"Datos insuficientes en {tf}"
            )

        df = pd.DataFrame(velas)

        df["time"] = (
            pd.to_datetime(df["time"], unit="s", utc=True)
            .dt.tz_convert("America/Bogota")
        )

        df = (
            df.sort_values("time")
            .drop_duplicates(subset="time")
            .reset_index(drop=True)
        )

        precios = df[["open", "high", "low", "close"]]

        if (
            len(df) < 600
            or not np.isfinite(precios.to_numpy()).all()
            or (precios <= 0).any().any()
            or (df["high"] < precios.max(axis=1)).any()
            or (df["low"] > precios.min(axis=1)).any()
        ):
            raise RuntimeError(f"Datos inválidos en {tf}")

        df = calcular_indicadores(df)
        df = detectar_estructura(df, ventana=3)
        df = detectar_zonas(df)

        nuevos_datos[tf] = df

    tick = mt5.symbol_info_tick(SIMBOLO)

    if (
        tick is None
        or tick.bid <= 0
        or tick.ask < tick.bid
        or tick.time <= 0
    ):
        raise RuntimeError("Cotización inválida")

    ahora = pd.Timestamp.now(tz="America/Bogota")

    hora_tick = pd.to_datetime(
        tick.time, unit="s", utc=True
    ).tz_convert("America/Bogota")

    antiguedad = (
        ahora - hora_tick
    ).total_seconds()

    if not -2 <= antiguedad <= 120:
        raise RuntimeError(
            "Cotización desactualizada o mercado cerrado"
        )

    cierre_m5 = (
        nuevos_datos["M5"]["time"].iloc[-1]
        + pd.Timedelta(minutes=5)
    )

    if not 0 <= (ahora - cierre_m5).total_seconds() <= 600:
        raise RuntimeError("Velas M5 desactualizadas")

    cotizacion = {
        "bid": float(tick.bid),
        "ask": float(tick.ask),
        "spread": round(tick.ask - tick.bid, 3),
        "fecha_tick": hora_tick.isoformat()
    }

    return nuevos_datos, cotizacion

def construir_contexto_optimizado(datos, cotizacion):

    contexto = {
        "proyecto": "AI Gold Trader",
        "instrumento": SIMBOLO,
        "modo": "Investigación DEMO",
        "zona_horaria": "America/Bogota",
        "fecha_generacion": pd.Timestamp.now(
            tz="America/Bogota"
        ).isoformat(),

        "cotizacion": cotizacion,

        "advertencias": {
            "machine_learning_validado": False,
            "backtesting_rentable": False,
            "noticias_disponibles": False,
            "ejecucion_permitida": False
        },

        "temporalidades": {}
    }

    for tf, df in datos.items():

        ultima = df.iloc[-1]

        resumen = analizar_temporalidad(df)

        resumen["Fecha_apertura_vela"] = (
            ultima["time"].isoformat()
        )

        resumen["ATR_porcentaje"] = round(
            float(ultima["ATR_PCT"]), 4
        )

        resumen["Estructura_SMC"] = (
            ultima["ESTRUCTURA"]
        )

        resumen["Swing_High"] = (
            ultima["NIVEL_HIGH"]
        )

        resumen["Swing_Low"] = (
            ultima["NIVEL_LOW"]
        )

        eventos = df[df["EVENTO"] != ""].tail(3)

        eventos = eventos[["time", "EVENTO", "close"]].copy()

        eventos["time"] = eventos["time"].map(
            lambda x: x.isoformat()
        )

        recientes = df.tail(50)

        resumen["FVG_alcistas_50"] = int(
            (recientes["FVG"] == "ALCISTA").sum()
        )

        resumen["FVG_bajistas_50"] = int(
            (recientes["FVG"] == "BAJISTA").sum()
        )

        resumen["Barridos_superiores_50"] = int(
            recientes["LIQUIDEZ_ALTA"].sum()
        )

        resumen["Barridos_inferiores_50"] = int(
            recientes["LIQUIDEZ_BAJA"].sum()
        )

        columnas = [
            "time", "open", "high",
            "low", "close", "tick_volume"
        ]

        velas = df[columnas].tail(5).copy()

        velas["time"] = velas["time"].map(
            lambda x: x.isoformat()
        )

        contexto["temporalidades"][tf] = {

            "resumen": convertir_json(
                pd.DataFrame([resumen])
            )[0],

            "eventos_recientes": convertir_json(eventos),

            "ultimas_velas": convertir_json(velas)
        }

    contexto["backtesting_historico"] = convertir_json(
        df_backtesting[[
            "Umbral",
            "Operaciones",
            "Win Rate (%)",
            "Resultado neto",
            "Expectativa",
            "Profit Factor"
        ]].round(4)
    )

    return json.dumps(
        contexto,
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":")
    )

def calcular_plan_virtual(
    direccion,
    bid,
    ask,
    distancia_sl,
    saldo_virtual
):

    config = CONFIG_RIESGO

    cuenta = mt5.account_info()
    info = mt5.symbol_info(SIMBOLO)

    def rechazar(motivo):
        return {
            "Direccion": direccion,
            "Estado": "RECHAZADO",
            "Motivo": motivo
        }

    if cuenta is None or info is None:
        return rechazar("MT5 no disponible")

    if cuenta.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        return rechazar("Solo se permite cuenta DEMO")

    if direccion not in ["BUY", "SELL"]:
        return rechazar("Dirección inválida")

    valores = [bid, ask, distancia_sl, saldo_virtual]

    if not all(math.isfinite(v) for v in valores):
        return rechazar("Valores inválidos")

    if bid <= 0 or ask < bid:
        return rechazar("Cotización inválida")

    if saldo_virtual <= 0:
        return rechazar("Saldo virtual insuficiente")

    if distancia_sl <= 0:
        return rechazar("Distancia SL inválida")

    spread = ask - bid

    if spread > config["spread_maximo_precio"]:
        return rechazar("Spread demasiado alto")

    if distancia_sl <= spread:
        return rechazar("Stop Loss dentro del spread")

    riesgo_maximo = (
        saldo_virtual * config["riesgo_operacion"]
    )

    rr = config["relacion_riesgo_beneficio"]

    reserva = config["reserva_deslizamiento"]

    if direccion == "BUY":

        tipo = mt5.ORDER_TYPE_BUY

        entrada = ask
        sl = entrada - distancia_sl
        tp = entrada + distancia_sl * rr

        salida_adversa = sl - reserva

    else:

        tipo = mt5.ORDER_TYPE_SELL

        entrada = bid
        sl = entrada + distancia_sl
        tp = entrada - distancia_sl * rr

        salida_adversa = sl + reserva

    # Calcular pérdida con lotaje mínimo

    lote_minimo = info.volume_min

    perdida_minima = mt5.order_calc_profit(
        tipo,
        SIMBOLO,
        lote_minimo,
        entrada,
        salida_adversa
    )

    if perdida_minima is None:
        return rechazar("No se pudo calcular la pérdida")

    if not math.isfinite(perdida_minima):
        return rechazar("Pérdida calculada inválida")

    if perdida_minima >= 0:
        return rechazar("Cálculo de pérdida inconsistente")

    perdida_minima = abs(perdida_minima)

    if perdida_minima > riesgo_maximo:

        return {
            "Direccion": direccion,
            "Estado": "RECHAZADO",
            "Motivo": "Lotaje mínimo supera el riesgo",
            "Riesgo permitido": riesgo_maximo,
            "Perdida con lote minimo": perdida_minima
        }

    # Calcular lotaje máximo según presupuesto

    lote_teorico = (
        riesgo_maximo / perdida_minima
    ) * lote_minimo

    lote_limite = min(
        lote_teorico,
        config["lotaje_maximo"],
        info.volume_max
    )

    paso = info.volume_step

    if paso <= 0:
        return rechazar("Incremento de lote inválido")

    if lote_limite < lote_minimo:
        return rechazar("Lotaje insuficiente")

    lotaje = lote_minimo + math.floor(
        (lote_limite - lote_minimo) / paso + 1e-10
    ) * paso

    lotaje = round(lotaje, 8)

    # Calcular riesgo definitivo

    perdida = mt5.order_calc_profit(
        tipo, SIMBOLO, lotaje,
        entrada, salida_adversa
    )

    beneficio = mt5.order_calc_profit(
        tipo, SIMBOLO, lotaje,
        entrada, tp
    )

    margen = mt5.order_calc_margin(
        tipo, SIMBOLO, lotaje, entrada
    )

    if any(v is None for v in [
        perdida, beneficio, margen
    ]):
        return rechazar("Cálculos no disponibles")

    if not all(math.isfinite(v) for v in [
        perdida, beneficio, margen
    ]):
        return rechazar("Cálculos inválidos")

    if perdida >= 0 or beneficio <= 0 or margen < 0:
        return rechazar("Resultados inconsistentes")

    if abs(perdida) > riesgo_maximo + 1e-8:
        return rechazar("Riesgo superior al permitido")

    if margen > (
        saldo_virtual * config["max_margen_relativo"]
    ):
        return rechazar("Margen excesivo")

    return {

        "Direccion": direccion,
        "Estado": "APROBADO",
        "Motivo": "Cumple restricciones simuladas",

        "Entrada": entrada,
        "Stop Loss": sl,
        "Take Profit": tp,

        "Lotaje": lotaje,

        "Riesgo permitido": riesgo_maximo,

        "Perdida estimada": abs(perdida),

        "Beneficio estimado": beneficio,

        "Margen estimado": margen,

        "Spread": spread
    }

def abrir_posicion_virtual(plan):

    config = CONFIG_RIESGO

    if plan["Estado"] != "APROBADO":
        print("Operación rechazada por riesgo")
        return False

    if estado_bot["posicion_abierta"] is not None:
        print("Ya existe una posición abierta")
        return False

    if estado_bot["operaciones_diarias"] >= (
        config["max_operaciones_diarias"]
    ):
        print("Límite diario de operaciones alcanzado")
        return False

    limite_diario = (
        estado_bot["saldo_inicio_dia"]
        * config["perdida_maxima_diaria"]
    )

    perdida_proyectada = (
        -estado_bot["resultado_diario"]
        + plan["Perdida estimada"]
    )

    if perdida_proyectada > limite_diario:
        print("Límite diario de pérdidas")
        return False

    riesgo_actual = (
        estado_bot["saldo"]
        * config["riesgo_operacion"]
    )

    if plan["Perdida estimada"] > riesgo_actual:
        print("El plan supera el riesgo actual")
        return False

    posicion = plan.copy()

    posicion["Fecha apertura"] = (
        pd.Timestamp.now(tz="America/Bogota")
    )

    estado_bot["posicion_abierta"] = posicion

    estado_bot["operaciones_diarias"] += 1

    print("POSICIÓN VIRTUAL ABIERTA")
    print("Dirección:", posicion["Direccion"])
    print("Entrada:", posicion["Entrada"])
    print("Lotaje:", posicion["Lotaje"])
    print("Stop Loss:", posicion["Stop Loss"])
    print("Take Profit:", posicion["Take Profit"])

    return True

def monitorear_posicion_virtual(bid, ask):

    posicion = estado_bot["posicion_abierta"]

    if posicion is None:
        return "SIN POSICIONES"

    if (
        not math.isfinite(bid)
        or not math.isfinite(ask)
        or bid <= 0
        or ask < bid
    ):
        return "COTIZACION INVALIDA"

    direccion = posicion["Direccion"]

    motivo = None

    if direccion == "BUY":

        precio = bid
        tipo = mt5.ORDER_TYPE_BUY

        if precio <= posicion["Stop Loss"]:
            motivo = "STOP LOSS"

        elif precio >= posicion["Take Profit"]:
            motivo = "TAKE PROFIT"

    else:

        precio = ask
        tipo = mt5.ORDER_TYPE_SELL

        if precio >= posicion["Stop Loss"]:
            motivo = "STOP LOSS"

        elif precio <= posicion["Take Profit"]:
            motivo = "TAKE PROFIT"

    if motivo is None:

        print("Posición virtual en seguimiento")

        return "ABIERTA"

    # Aplicar reserva de deslizamiento

    reserva = CONFIG_RIESGO["reserva_deslizamiento"]

    precio_cierre = (
        precio - reserva
        if direccion == "BUY"
        else precio + reserva
    )

    resultado = mt5.order_calc_profit(

        tipo,

        SIMBOLO,

        posicion["Lotaje"],

        posicion["Entrada"],

        precio_cierre

    )

    if resultado is None or not math.isfinite(resultado):
        return "ERROR CALCULANDO RESULTADO"

    estado_bot["saldo"] += resultado

    estado_bot["resultado_diario"] += resultado

    registro = {

        **posicion,

        "Fecha cierre": pd.Timestamp.now(
            tz="America/Bogota"
        ),

        "Precio cierre": precio_cierre,

        "Motivo cierre": motivo,

        "Resultado USD": resultado,

        "Saldo posterior": estado_bot["saldo"]

    }

    estado_bot["historial"].append(registro)

    estado_bot["posicion_abierta"] = None

    print("POSICIÓN VIRTUAL CERRADA")
    print("Motivo:", motivo)
    print("Resultado:", round(resultado, 4))
    print("Saldo virtual:", round(estado_bot["saldo"], 4))

    return motivo

def obtener_decision_ia(datos, cotizacion):

    contexto = construir_contexto_optimizado(
        datos,
        cotizacion
    )

    respuesta = cliente.responses.create(

        model=MODELO_IA,

        instructions=INSTRUCCIONES_DECISION,

        input=contexto,

        text={
            "format": {
                "type": "json_schema",
                "name": "decision_paper_trading",
                "strict": True,
                "schema": ESQUEMA_DECISION
            }
        },

        max_output_tokens=600,

        store=False
    )

    estado_bot["consultas_ia"] += 1

    if respuesta.usage:

        estado_bot["tokens_entrada"] += (
            respuesta.usage.input_tokens
        )

        estado_bot["tokens_salida"] += (
            respuesta.usage.output_tokens
        )

    if respuesta.status != "completed":
        raise RuntimeError(
            "Respuesta de IA incompleta"
        )

    if not respuesta.output_text:
        raise RuntimeError(
            "La IA no generó una decisión"
        )

    decision = json.loads(
        respuesta.output_text
    )

    if decision["decision"] not in [
        "BUY", "SELL", "WAIT"
    ]:
        raise RuntimeError("Decisión inválida")

    return decision

def obtener_tick_valido():

    terminal = mt5.terminal_info()
    cuenta = mt5.account_info()

    if terminal is None or not terminal.connected:
        raise RuntimeError("MT5 desconectado")

    if cuenta is None:
        raise RuntimeError("Cuenta no disponible")

    if cuenta.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise RuntimeError("Solo cuenta DEMO")

    tick = mt5.symbol_info_tick(SIMBOLO)

    if tick is None:
        raise RuntimeError("Cotización no disponible")

    bid = float(tick.bid)
    ask = float(tick.ask)

    if (
        not math.isfinite(bid)
        or not math.isfinite(ask)
        or bid <= 0
        or ask < bid
        or tick.time <= 0
    ):
        raise RuntimeError("Cotización inválida")

    fecha_tick = pd.to_datetime(
        tick.time,
        unit="s",
        utc=True
    ).tz_convert("America/Bogota")

    ahora = pd.Timestamp.now(
        tz="America/Bogota"
    )

    antiguedad = (
        ahora - fecha_tick
    ).total_seconds()

    if not -2 <= antiguedad <= 30:

        raise RuntimeError(
            "Mercado cerrado o cotización desactualizada"
        )

    return {

        "bid": bid,
        "ask": ask,
        "spread": ask - bid,
        "fecha_tick": fecha_tick.isoformat()
    }

def ejecutar_ciclo_paper():

    if CONFIG_RIESGO["ejecucion_real"]:
        raise RuntimeError(
            "La ejecución real debe permanecer desactivada"
        )

    ahora = pd.Timestamp.now(
        tz="America/Bogota"
    )

    print("\n" + "=" * 50)
    print("AI GOLD TRADER")
    print("Fecha:", ahora)
    print("=" * 50)

    # 1. Obtener cotización válida

    tick = obtener_tick_valido()

    # 2. Si existe una posición, monitorearla

    if estado_bot["posicion_abierta"] is not None:

        return monitorear_posicion_virtual(
            tick["bid"],
            tick["ask"]
        )

    # 3. Reiniciar límites cuando cambia el día

    if estado_bot["fecha_dia"] != ahora.date():

        estado_bot["fecha_dia"] = ahora.date()

        estado_bot["saldo_inicio_dia"] = (
            estado_bot["saldo"]
        )

        estado_bot["resultado_diario"] = 0.0
        estado_bot["operaciones_diarias"] = 0

    # 4. Verificar límites diarios

    if estado_bot["operaciones_diarias"] >= (
        CONFIG_RIESGO["max_operaciones_diarias"]
    ):
        print("Límite diario alcanzado")
        return "WAIT"

    limite_diario = (
        estado_bot["saldo_inicio_dia"]
        * CONFIG_RIESGO["perdida_maxima_diaria"]
    )

    if estado_bot["resultado_diario"] <= -limite_diario:

        print("Límite de pérdidas alcanzado")
        return "WAIT"

    if tick["spread"] > CONFIG_RIESGO[
        "spread_maximo_precio"
    ]:
        print("Spread excesivo")
        return "WAIT"

    # 5. Actualizar información del mercado

    datos, cotizacion = actualizar_mercado()

    fecha_vela = datos["M5"]["time"].iloc[-1]

    # Evitar consultas repetidas

    if fecha_vela == estado_bot[
        "ultima_vela_analizada"
    ]:
        print("Esta vela M5 ya fue analizada")
        return "WAIT"

    estado_bot["ultima_vela_analizada"] = fecha_vela

    # 6. Consultar inteligencia artificial

    print("Consultando inteligencia artificial...")

    decision = obtener_decision_ia(
        datos,
        cotizacion
    )

    print("Decisión IA:", decision["decision"])
    print("Contexto:", decision["contexto"])
    print("Justificación:", decision["justificacion"])
    print("Incertidumbre:", decision["incertidumbre"])

    registro = {

        "fecha": ahora.isoformat(),
        "vela_m5": fecha_vela.isoformat(),
        "respuesta_ia": decision,
        "resultado_gestor": None
    }

    # 7. Evaluar decisión

    if (
        decision["decision"] == "WAIT"
        or decision["incertidumbre"] == "ALTA"
    ):

        registro["resultado_gestor"] = "ESPERAR"

        estado_bot["decisiones"].append(registro)

        print("No se abrirá ninguna posición virtual")

        return "WAIT"

    # 8. Obtener precios actualizados después de la IA

    tick_nuevo = obtener_tick_valido()

    atr = float(datos["M5"]["ATR"].iloc[-1])

    if not math.isfinite(atr) or atr <= 0:

        registro["resultado_gestor"] = "ATR INVÁLIDO"

        estado_bot["decisiones"].append(registro)

        return "WAIT"

    # Rechazar si cambió demasiado el precio

    variacion = abs(
        tick_nuevo["bid"] - cotizacion["bid"]
    )

    if variacion > 0.25 * atr:

        registro["resultado_gestor"] = (
            "PRECIO CAMBIÓ DURANTE EL ANÁLISIS"
        )

        estado_bot["decisiones"].append(registro)

        print("Hipótesis desactualizada")

        return "WAIT"

    # 9. Calcular riesgo independiente

    plan = calcular_plan_virtual(

        direccion=decision["decision"],

        bid=tick_nuevo["bid"],

        ask=tick_nuevo["ask"],

        distancia_sl=atr,

        saldo_virtual=estado_bot["saldo"]
    )

    print("\nEVALUACIÓN DEL RIESGO")

    display(pd.DataFrame([plan]))

    registro["plan"] = plan

    # 10. Abrir exclusivamente en el simulador

    if plan["Estado"] == "APROBADO":

        abierta = abrir_posicion_virtual(plan)

        registro["resultado_gestor"] = (
            "ABIERTA VIRTUAL"
            if abierta else "RECHAZADA"
        )

    else:

        registro["resultado_gestor"] = (
            "RECHAZADA POR RIESGO"
        )

        print("Motivo:", plan["Motivo"])

    estado_bot["decisiones"].append(registro)

    print("\nSaldo virtual:", estado_bot["saldo"])

    return registro["resultado_gestor"]

def serializar_estado(valor):

    if isinstance(valor, (datetime, date, pd.Timestamp)):
        return valor.isoformat()

    if isinstance(valor, np.generic):
        return valor.item()

    raise TypeError(f"Tipo no compatible: {type(valor)}")

def guardar_estado_bot():

    temporal = ARCHIVO_ESTADO.with_suffix(".tmp")

    temporal.write_text(
        json.dumps(
            estado_bot,
            ensure_ascii=False,
            indent=2,
            default=serializar_estado,
            allow_nan=False
        ),
        encoding="utf-8"
    )

    # Reemplazar solamente cuando termine la escritura

    temporal.replace(ARCHIVO_ESTADO)

def cargar_estado_bot():

    global estado_bot

    if ARCHIVO_ESTADO.exists():

        recuperado = json.loads(
            ARCHIVO_ESTADO.read_text(encoding="utf-8")
        )

        if recuperado["modo"] != "PAPER_TRADING":
            raise RuntimeError("Estado incompatible")

        recuperado["fecha_dia"] = date.fromisoformat(
            recuperado["fecha_dia"]
        )

        ultima = recuperado["ultima_vela_analizada"]

        if ultima is not None:

            recuperado["ultima_vela_analizada"] = (
                pd.Timestamp(ultima)
            )

        estado_bot = recuperado

        print("Estado anterior recuperado")

    else:

        print("Creando archivo de estado")

def verificar_cambio_dia():

    hoy = pd.Timestamp.now(
        tz="America/Bogota"
    ).date()

    if estado_bot["fecha_dia"] != hoy:

        estado_bot["fecha_dia"] = hoy

        estado_bot["saldo_inicio_dia"] = (
            estado_bot["saldo"]
        )

        estado_bot["resultado_diario"] = 0.0

        estado_bot["operaciones_diarias"] = 0

        estado_bot["intentos_ia_dia"] = 0

        guardar_estado_bot()

        print("Contadores diarios reiniciados")

def obtener_ultima_vela_m5():

    velas = mt5.copy_rates_from_pos(
        SIMBOLO,
        mt5.TIMEFRAME_M5,
        1,
        1
    )

    if velas is None or len(velas) == 0:
        return None

    return pd.to_datetime(
        velas[-1]["time"],
        unit="s",
        utc=True
    ).tz_convert("America/Bogota")

def ejecutar_paso_autonomo(permitir_consulta=True):

    if CONFIG_RIESGO["ejecucion_real"]:
        raise RuntimeError("Ejecución real prohibida")

    verificar_cambio_dia()

    # 1. Consultar cotización

    try:

        tick = obtener_tick_valido()

    except RuntimeError:

        return "ESPERANDO MERCADO O CONEXION"

    # 2. Monitorear posición existente

    posicion = estado_bot["posicion_abierta"]

    if posicion is not None:

        if posicion["Direccion"] == "BUY":

            debe_cerrar = (
                tick["bid"] <= posicion["Stop Loss"]
                or
                tick["bid"] >= posicion["Take Profit"]
            )

        else:

            debe_cerrar = (
                tick["ask"] >= posicion["Stop Loss"]
                or
                tick["ask"] <= posicion["Take Profit"]
            )

        if debe_cerrar:

            resultado = monitorear_posicion_virtual(
                tick["bid"],
                tick["ask"]
            )

            guardar_estado_bot()

            return resultado

        return "MONITOREANDO POSICION"

    # 3. Comprobar restricciones

    if not permitir_consulta:
        return "LIMITE DE SESION"

    if estado_bot["intentos_ia_dia"] >= (
        CONFIG_AUTONOMIA["max_intentos_ia_diarios"]
    ):

        return "LIMITE DIARIO DE IA"

    if estado_bot["operaciones_diarias"] >= (
        CONFIG_RIESGO["max_operaciones_diarias"]
    ):

        return "LIMITE DE OPERACIONES"

    limite_perdida = (
        estado_bot["saldo_inicio_dia"]
        * CONFIG_RIESGO["perdida_maxima_diaria"]
    )

    if estado_bot["resultado_diario"] <= -limite_perdida:
        return "LIMITE DE PERDIDAS"

    if tick["spread"] > (
        CONFIG_RIESGO["spread_maximo_precio"]
    ):

        return "SPREAD EXCESIVO"

    # 4. Verificar si existe nueva vela

    ultima_vela = obtener_ultima_vela_m5()

    if ultima_vela is None:
        return "SIN DATOS M5"

    if estado_bot["ultima_vela_analizada"] is not None:

        if ultima_vela <= estado_bot["ultima_vela_analizada"]:
            return "ESPERANDO NUEVA VELA M5"

    ultimo_intento = estado_bot["ultima_vela_intentada"]

    if ultimo_intento is not None:

        if ultima_vela <= pd.Timestamp(ultimo_intento):
            return "ESPERANDO NUEVA VELA M5"

    # 5. Registrar el intento antes de consultar

    estado_bot["ultima_vela_intentada"] = (
        ultima_vela.isoformat()
    )

    estado_bot["intentos_ia_dia"] += 1

    guardar_estado_bot()

    # 6. Ejecutar motor de decisiones existente

    try:

        resultado = ejecutar_ciclo_paper()

        return resultado

    finally:

        guardar_estado_bot()

def inicializar_estado():
    if CONFIG_RIESGO.get('ejecucion_real') is not False:
        raise RuntimeError('Solo PAPER TRADING')
    if not ARCHIVO_ESTADO.is_file():
        raise RuntimeError('No se encontró el historial persistente. No se creará un saldo nuevo automáticamente.')
    cargar_estado_bot()
    estado_bot.setdefault('intentos_ia_dia', estado_bot['consultas_ia'])
    estado_bot.setdefault('ultima_vela_intentada', None)
