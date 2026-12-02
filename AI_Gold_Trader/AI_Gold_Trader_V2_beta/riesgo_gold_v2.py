"""Cálculo experimental; no envía órdenes."""
import math
SIMBOLO="XAUUSDm"

def positivo(x):
    return math.isfinite(float(x)) and float(x) > 0

def plan_riesgo(mt5, cuenta, info, bid, ask, atr, direccion):
    """Regla experimental fijada antes de observar el resultado: SL >= 1 ATR M5."""
    capital = min(float(cuenta.balance), float(cuenta.equity), 1000.0)
    resultado = {'direccion': direccion, 'atr_m5': atr, 'capital_referencia_usd': capital,
                 'riesgo_maximo_usd': .01 * capital, 'estado': 'RECHAZADO'}
    def rechazar(motivo):
        resultado['motivo'] = motivo
        return resultado
    if direccion not in ('BUY', 'SELL') or not all(positivo(x) for x in (capital, bid, ask, atr, info.point)) or ask < bid:
        return rechazar('Datos inválidos')
    spread = ask-bid
    resultado['spread'] = spread
    if spread > .50 + 1e-9:
        return rechazar('Spread superior a 0.50')
    volumen = float(info.volume_min)
    if not positivo(volumen) or volumen > .01 + 1e-9 or volumen > float(info.volume_max) or not positivo(info.volume_step):
        return rechazar('Lotaje mínimo incompatible con límite de 0.01')
    paso = float(info.trade_tick_size or info.point)
    if not positivo(paso):
        return rechazar('Tamaño de tick inválido')
    minimo = max(0, int(info.trade_stops_level), int(info.trade_freeze_level))*float(info.point)
    distancia = max(atr, spread + minimo + 2*paso)
    compra = direccion == 'BUY'
    entrada = ask if compra else bid
    tipo = mt5.ORDER_TYPE_BUY if compra else mt5.ORDER_TYPE_SELL
    # Redondeo hacia fuera: no reducir accidentalmente la protección requerida.
    sl = round((math.floor((entrada-distancia)/paso+1e-8) if compra else math.ceil((entrada+distancia)/paso-1e-8))*paso, info.digits)
    distancia_real = abs(entrada-sl)
    tp = round((math.ceil((entrada+2*distancia_real)/paso-1e-8) if compra else math.floor((entrada-2*distancia_real)/paso+1e-8))*paso, info.digits)
    resultado.update(volumen=volumen, entrada=entrada, sl=sl, tp=tp,
                     distancia_sl=distancia_real, distancia_minima_broker=minimo)
    if not (0 < sl < bid <= ask < tp if compra else 0 < tp < bid <= ask < sl):
        return rechazar('SL/TP no válidos')
    # Reserva de 0.10 en ambos extremos; no es un límite garantizado.
    perdida = mt5.order_calc_profit(tipo, SIMBOLO, volumen, entrada+(.10 if compra else -.10), sl+(-.10 if compra else .10))
    beneficio = mt5.order_calc_profit(tipo, SIMBOLO, volumen, entrada, tp)
    margen = mt5.order_calc_margin(tipo, SIMBOLO, volumen, entrada)
    if any(x is None or not math.isfinite(float(x)) for x in (perdida, beneficio, margen)):
        return rechazar('Cálculos del bróker no disponibles')
    perdida, beneficio, margen = map(float,(perdida,beneficio,margen))
    resultado.update(perdida_estimada_usd=-perdida, beneficio_bruto_estimado_usd=beneficio, margen_estimado_usd=margen)
    if perdida >= 0 or beneficio <= 0 or margen <= 0:
        return rechazar('Cálculos inconsistentes')
    if -perdida > .01*capital+1e-8:
        return rechazar('El lote mínimo supera el presupuesto de riesgo con SL de 1 ATR')
    if not math.isfinite(float(cuenta.margin_free)) or margen > min(.20*capital,float(cuenta.margin_free)):
        return rechazar('Margen excesivo o insuficiente')
    resultado.update(estado='VIABLE_EN_CALCULO', motivo='Supera cálculo preliminar; no autoriza una orden')
    return resultado
