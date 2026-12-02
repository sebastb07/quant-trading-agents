"""AI Gold Trader: auditoría histórica aproximada de viabilidad (solo lectura, DEMO).
No ejecuta órdenes, no consulta OpenAI ni cambia los límites del motor.
"""
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import json
import numpy as np
import pandas as pd


def calcular_viabilidad_historica(velas, point, paso, minimo_broker,
                                  capital, sensibilidad, reserva=0.20):
    """Sensibilidad USD por unidad de precio, para el lote mínimo vigente."""
    parametros = [point, paso, capital, sensibilidad, reserva, minimo_broker]
    if not np.isfinite(parametros).all() or min(point, paso, capital, sensibilidad) <= 0 or min(reserva, minimo_broker) < 0:
        raise ValueError('Parámetros de riesgo inválidos')
    df = pd.DataFrame(velas).copy()
    necesarias = ['time','open','high','low','close','spread']
    if not set(necesarias).issubset(df.columns):
        raise ValueError('Faltan columnas de velas')
    df = df.sort_values('time').drop_duplicates('time').reset_index(drop=True)
    if len(df) < 300:
        raise ValueError('Se necesitan al menos 300 velas para el calentamiento ATR')
    precios = df[['open','high','low','close']].to_numpy(dtype=float)
    if (not np.isfinite(precios).all() or (precios <= 0).any()
        or (df.high < df[['open','close','low']].max(axis=1)).any()
        or (df.low > df[['open','close','high']].min(axis=1)).any()):
        raise ValueError('OHLC inválidos')
    tr = pd.concat([df.high-df.low,(df.high-df.close.shift()).abs(),
                    (df.low-df.close.shift()).abs()],axis=1).max(axis=1)
    df['atr'] = tr.ewm(alpha=1/14,adjust=False,min_periods=14).mean()
    df['spread_precio'] = df.spread.astype(float)*point
    df = df.iloc[250:].copy()
    # Un spread cero en la historia no se interpreta como ausencia comprobada de costo.
    df['spread_conocido'] = np.isfinite(df.spread_precio) & (df.spread_precio > 0)
    spread = df.spread_precio.where(df.spread_conocido)
    # Redondear hacia arriba y reservar un tick extra para la aproximación histórica.
    dist = np.maximum(df.atr, spread+minimo_broker+2*paso)
    df['perdida_estimada'] = (np.ceil(dist/paso)*paso+paso+reserva)*sensibilidad
    df['pasa_riesgo'] = df.spread_conocido & (spread <= .50+1e-9) & (df.perdida_estimada <= .01*capital+1e-9)
    df['equity_teorica'] = df.perdida_estimada/.01
    # Límite inferior optimista: sin costos ni mínimo del broker.
    df['pasa_atr_solo'] = df.atr*sensibilidad <= .01*capital+1e-9
    return df


def auditar_historia(mt5, carpeta, n_velas=20000):
    simbolo = 'XAUUSDm'
    if not mt5.initialize():
        raise RuntimeError('No se pudo inicializar MT5')
    c, t = mt5.account_info(), mt5.terminal_info()
    if c is None or t is None or not t.connected:
        raise RuntimeError('MT5 no conectado')
    if c.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO or 'exness' not in str(c.server).lower() or c.currency != 'USD':
        raise RuntimeError('Solo cuenta Exness DEMO en USD')
    identidad = (c.login,c.server)
    capital = min(float(c.balance),float(c.equity),100.0)
    if not mt5.symbol_select(simbolo,True):
        raise RuntimeError('Símbolo no disponible')
    info,tick = mt5.symbol_info(simbolo),mt5.symbol_info_tick(simbolo)
    if info is None or tick is None:
        raise RuntimeError('Información del instrumento no disponible')
    lote = float(info.volume_min)
    if not np.isfinite(lote) or not 0 < lote <= .01+1e-9 or lote > float(info.volume_max):
        raise RuntimeError('Lote mínimo incompatible')
    point,paso = float(info.point),float(info.trade_tick_size or info.point)
    minimo = max(0,info.trade_stops_level,info.trade_freeze_level)*point
    if not np.isfinite([point,paso,tick.ask,tick.bid]).all() or min(point,paso,tick.bid,tick.ask)<=0 or tick.ask<tick.bid:
        raise RuntimeError('Cotización o especificación inválida')
    # Calibrar la aproximación USD/unidad con los cálculos del broker, no con órdenes.
    perdidas = [mt5.order_calc_profit(mt5.ORDER_TYPE_BUY,simbolo,lote,tick.ask,tick.ask-1),
                mt5.order_calc_profit(mt5.ORDER_TYPE_SELL,simbolo,lote,tick.bid,tick.bid+1)]
    if any(x is None or not np.isfinite(x) or x>=0 for x in perdidas):
        raise RuntimeError('No se pudo calibrar el cálculo de riesgo')
    sensibilidad = max(-float(x) for x in perdidas)
    velas = mt5.copy_rates_from_pos(simbolo,mt5.TIMEFRAME_M5,1,int(n_velas))
    if velas is None or len(velas)<300:
        raise RuntimeError('Historial M5 insuficiente')
    c2 = mt5.account_info()
    if c2 is None or (c2.login,c2.server)!=identidad or c2.trade_mode!=mt5.ACCOUNT_TRADE_MODE_DEMO:
        raise RuntimeError('Cuenta cambió durante la consulta')
    df = calcular_viabilidad_historica(velas,point,paso,minimo,capital,sensibilidad)
    conocidos = df.loc[df.spread_conocido]
    aptos = int(df.pasa_riesgo.sum())
    percentiles = [10,25,50,75,90,95]
    informe = {'modo':'SOLO_LECTURA_DEMO','simbolo':simbolo,'fecha_utc':datetime.now(timezone.utc).isoformat(),
      'capital_referencia_usd':capital,'tope_capital_motor_usd':100.0,'riesgo_maximo_usd':capital*.01,
      'lote_minimo':lote,'sensibilidad_usd_por_unidad':sensibilidad,'reserva_precio':.20,
      'velas_recibidas':len(velas),'velas_evaluadas':len(df),
      'primera_vela_utc':pd.to_datetime(df.time.iloc[0],unit='s',utc=True).isoformat(),
      'ultima_vela_utc':pd.to_datetime(df.time.iloc[-1],unit='s',utc=True).isoformat(),
      'velas_spread_desconocido':int((~df.spread_conocido).sum()),
      'velas_aptas_riesgo_spread':aptos,
      'porcentaje_apto_sobre_total':100*aptos/len(df),
      'porcentaje_apto_con_spread_conocido':100*aptos/len(conocidos) if len(conocidos) else None,
      'porcentaje_atr_solo_sin_costos':100*float(df.pasa_atr_solo.mean()),
      'percentiles_atr':{str(p):float(df.atr.quantile(p/100)) for p in percentiles},
      'percentiles_equity_teorica_sin_tope':{str(p):float(conocidos.equity_teorica.quantile(p/100)) for p in percentiles} if len(conocidos) else {},
      'ordenes_enviadas':0,'consultas_openai':0,
      'limitaciones':['Filtro aproximado de riesgo y spread, no backtest ni autorización de operaciones.',
      'ATR al cierre de cada vela, spread histórico de la vela, no cotización ejecutable posterior.',
      'Sensibilidad y restricciones del broker actuales aplicadas a datos históricos.',
      'Sin comisiones, swaps, margen histórico ni verificación de señales de IA.',
      'Equity teórica sin tope es una comparación matemática, no una recomendación de capital. El motor sigue limitado a USD 100.',
      'No se puede garantizar una pérdida máxima con un SL.']}
    destino=Path(carpeta)/'pruebas_integracion'
    destino.mkdir(parents=True,exist_ok=True)
    ruta=destino/('historia_riesgo_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8]+'.json')
    tmp=ruta.with_suffix('.tmp')
    tmp.write_text(json.dumps(informe,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(ruta)
    print('Velas evaluadas:',len(df))
    print('Aptas por riesgo y spread:',aptos,f'({100*aptos/len(df):.2f}%)')
    print('Informe:',ruta)
    return informe
