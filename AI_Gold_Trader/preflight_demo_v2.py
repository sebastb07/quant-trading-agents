"""AI Gold Trader: diagnóstico de viabilidad de riesgo, exclusivamente DEMO.
No consulta OpenAI, no envía ni modifica órdenes y no cambia el motor existente.
"""
import json
import math
import time
from datetime import datetime, timezone
from pathlib import Path
from uuid import uuid4

SIMBOLO = 'XAUUSDm'


def positivo(x):
    return math.isfinite(float(x)) and float(x) > 0


def plan_riesgo(mt5, cuenta, info, bid, ask, atr, direccion):
    """Regla experimental fijada antes de observar el resultado: SL >= 1 ATR M5."""
    capital = min(float(cuenta.balance), float(cuenta.equity), 100.0)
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


def auditar_viabilidad(motor, carpeta):
    mt5 = motor.mt5
    destino = Path(carpeta)/'pruebas_integracion'
    destino.mkdir(parents=True, exist_ok=True)
    ruta = destino/('viabilidad_v2_'+datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8]+'.json')
    informe = {'modo':'SOLO_DIAGNOSTICO', 'simbolo':SIMBOLO,'inicio_utc':datetime.now(timezone.utc).isoformat(), 'envio_orden_intentado':False,'consultas_openai':0,'estado':'BLOQUEADO','planes':[]}
    try:
        if not mt5.initialize(): raise RuntimeError('MT5 no inicializado')
        t,c = mt5.terminal_info(),mt5.account_info()
        if t is None or not t.connected or c is None: raise RuntimeError('MT5 no conectado')
        if c.trade_mode != mt5.ACCOUNT_TRADE_MODE_DEMO or 'exness' not in str(c.server).lower() or c.currency != 'USD': raise RuntimeError('Solo cuenta Exness DEMO en USD')
        identidad=(c.login,c.server)
        p,o=mt5.positions_get(),mt5.orders_get()
        if p is None or o is None or p or o: raise RuntimeError('Cuenta no vacía o estado no verificable')
        informe.update(balance=float(c.balance),equity=float(c.equity),permisos={'algo_trading':bool(t.trade_allowed),'api_python':not bool(t.tradeapi_disabled),'cuenta_trading':bool(c.trade_allowed),'cuenta_robots':bool(c.trade_expert)})
        if motor.SIMBOLO != SIMBOLO: raise RuntimeError('Símbolo del motor no coincide')
        datos,_ = motor.actualizar_mercado()
        atr=float(datos['M5']['ATR'].iloc[-1])
        if not positivo(atr): raise RuntimeError('ATR inválido')
        info=mt5.symbol_info(SIMBOLO)
        tick=mt5.symbol_info_tick(SIMBOLO)
        c2=mt5.account_info()
        if c2 is None or (c2.login,c2.server)!=identidad or c2.trade_mode!=mt5.ACCOUNT_TRADE_MODE_DEMO or c2.currency!='USD': raise RuntimeError('Cuenta cambió')
        if info is None or tick is None: raise RuntimeError('Símbolo/cotización no disponible')
        if info.trade_mode != getattr(mt5,'SYMBOL_TRADE_MODE_FULL',4): raise RuntimeError('Símbolo no admite ambos sentidos')
        edad=time.time()-(getattr(tick,'time_msc',0) or tick.time*1000)/1000
        if not -2 <= edad <= 30: raise RuntimeError('Tick fuera de vigencia')
        bid,ask=float(tick.bid),float(tick.ask)
        if not all(positivo(x) for x in (bid,ask)) or ask<bid: raise RuntimeError('Cotización inválida')
        informe.update(atr_m5=atr,bid=bid,ask=ask,edad_tick_s=edad)
        informe['planes']=[plan_riesgo(mt5,c2,info,bid,ask,atr,d) for d in ('BUY','SELL')]
        informe['estado']='DIAGNOSTICO_COMPLETO'
    except Exception as e:
        informe['error']=str(e) if isinstance(e,RuntimeError) else type(e).__name__
    finally:
        informe['fin_utc']=datetime.now(timezone.utc).isoformat()
        informe['limitaciones']=['No envía órdenes ni realiza order_check','No incluye comisiones ni swaps','Deslizamiento reservado no garantiza pérdida máxima','1 ATR y 1% son parámetros experimentales, no estrategia validada']
        tmp=ruta.with_suffix('.tmp')
        tmp.write_text(json.dumps(informe,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
        tmp.replace(ruta)
        print('Estado:',informe['estado'])
        if 'error' in informe: print('Motivo:',informe['error'])
        for plan in informe['planes']:
            print(plan['direccion'],plan['estado'],plan['motivo'],'| pérdida estimada:',plan.get('perdida_estimada_usd','N/D'))
        print('Informe:',ruta)
    return informe
