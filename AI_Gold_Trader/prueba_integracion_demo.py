"""AI Gold Trader: prueba de integración, exclusivamente Exness DEMO.
No importa ni modifica el motor, ni decide operaciones por IA.
Usar ejecutar_prueba(...) desde el notebook con cliente y mt5 existentes.
"""
from datetime import datetime, timezone
from pathlib import Path
import json
import math
import time
import uuid

SIMBOLO = 'XAUUSDm'
VOLUMEN = 0.01
MAGIC = 26011301


def utc():
    return datetime.now(timezone.utc).isoformat()


def guardar(path, informe):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(informe, ensure_ascii=False, indent=2,
                              allow_nan=False), encoding='utf-8')
    tmp.replace(path)


def exigir(cond, mensaje):
    if not cond:
        raise RuntimeError(mensaje)


def cuenta_demo(mt5, identidad=None, comerciar=False):
    terminal, cuenta = mt5.terminal_info(), mt5.account_info()
    exigir(terminal is not None and terminal.connected and cuenta is not None,
           'MT5 desconectado o sin cuenta')
    exigir(cuenta.trade_mode == mt5.ACCOUNT_TRADE_MODE_DEMO,
           'BLOQUEADO: la cuenta no es DEMO')
    exigir('exness' in str(cuenta.server).lower(), 'BLOQUEADO: servidor no Exness')
    exigir(cuenta.currency == 'USD', 'La prueba requiere cuenta DEMO denominada en USD')
    actual = (cuenta.login, cuenta.server)
    exigir(identidad is None or actual == identidad, 'La cuenta cambió durante la prueba')
    if comerciar:
        exigir(terminal.trade_allowed and not terminal.tradeapi_disabled and
               cuenta.trade_allowed and cuenta.trade_expert,
               'Trading algorítmico/API deshabilitado en MT5 o en la cuenta')
    return cuenta, actual


def tick_valido(mt5):
    t = mt5.symbol_info_tick(SIMBOLO)
    exigir(t is not None, 'Sin cotización')
    bid, ask = float(t.bid), float(t.ask)
    marca = (getattr(t, 'time_msc', 0) or t.time * 1000) / 1000
    edad = time.time() - marca
    exigir(all(math.isfinite(x) for x in (bid, ask, edad)) and 0 < bid <= ask,
           'Cotización inválida')
    exigir(-2 <= edad <= 30, f'Cotización fuera de vigencia: {edad:.3f}s')
    return bid, ask, edad


def posiciones_y_ordenes(mt5):
    p, o = mt5.positions_get(), mt5.orders_get()
    exigir(p is not None and o is not None, 'No se pudo consultar posiciones/órdenes')
    return list(p), list(o)


def vacia(mt5):
    p, o = posiciones_y_ordenes(mt5)
    exigir(not p and not o, 'La cuenta DEMO debe estar sin posiciones ni órdenes pendientes')


def preparar(mt5, identidad):
    c, _ = cuenta_demo(mt5, identidad, comerciar=True)
    vacia(mt5)
    info = mt5.symbol_info(SIMBOLO)
    exigir(info is not None, 'Información del símbolo no disponible')
    exigir(info.trade_mode == getattr(mt5, 'SYMBOL_TRADE_MODE_FULL', 4),
           'El símbolo no permite compraventa completa')
    exigir(info.volume_min <= VOLUMEN <= info.volume_max and info.volume_step > 0 and
           abs((VOLUMEN-info.volume_min)/info.volume_step - round((VOLUMEN-info.volume_min)/info.volume_step)) < 1e-7,
           'El volumen 0.01 no está permitido')
    # FOK evita ejecuciones parciales de apertura. Si no existe, no se envía nada.
    exigir(int(info.filling_mode) & 1, 'FOK no disponible; se cancela esta prueba conservadora')
    bid, ask, edad = tick_valido(mt5)
    spread = ask-bid
    exigir(spread <= .50 + 1e-9, 'Spread superior a 0.50 USD')
    point = float(info.point)
    paso = float(info.trade_tick_size or point)
    exigir(point > 0 and paso > 0, 'Tamaño de tick inválido')
    min_stop = max(int(info.trade_stops_level), int(info.trade_freeze_level))*point
    distancia = max(.50, spread + min_stop + 2*paso)
    sl = round(math.floor((ask-distancia)/paso+1e-8)*paso, info.digits)
    tp = round(math.ceil((ask+2*distancia)/paso-1e-8)*paso, info.digits)
    exigir(0 < sl < bid <= ask < tp, 'SL/TP inválidos')
    # Reserva experimental en entrada y salida. No es una garantía de pérdida máxima.
    perdida = mt5.order_calc_profit(mt5.ORDER_TYPE_BUY, SIMBOLO, VOLUMEN, ask+.10, sl-.10)
    margen = mt5.order_calc_margin(mt5.ORDER_TYPE_BUY, SIMBOLO, VOLUMEN, ask)
    capital = min(float(c.balance), float(c.equity), 100.0)
    exigir(capital > 0 and perdida is not None and margen is not None and
           all(math.isfinite(x) for x in (perdida, margen, capital)), 'Cálculo de riesgo no disponible')
    exigir(0 < -perdida <= .01*capital + 1e-9, 'Riesgo estimado supera el 1% del capital de prueba')
    exigir(0 < margen <= .20*capital and margen <= c.margin_free, 'Margen excesivo o insuficiente')
    req = dict(action=mt5.TRADE_ACTION_DEAL, symbol=SIMBOLO, volume=VOLUMEN,
               type=mt5.ORDER_TYPE_BUY, price=ask, sl=sl, tp=tp,
               deviation=max(1, int(.10/point)), magic=MAGIC,
               comment='AGT demo test', type_time=mt5.ORDER_TIME_GTC,
               type_filling=mt5.ORDER_FILLING_FOK)
    check = mt5.order_check(req)
    exigir(check is not None, 'order_check sin respuesta')
    exigir(check.retcode == 0, f'order_check rechazó: {check.retcode} {check.comment}')
    detalle = dict(bid=bid, ask=ask, spread=spread, edad_tick_s=edad,
                   volumen=VOLUMEN, sl=sl, tp=tp, riesgo_estimado_usd=-perdida,
                   riesgo_maximo_usd=.01*capital, margen_estimado_usd=margen,
                   order_check_retcode=int(check.retcode))
    return req, detalle


def resumen_respuesta(r):
    if r is None:
        return {'respuesta': 'None; estado de ejecución desconocido'}
    return {k: getattr(r, k, None) for k in ('retcode', 'order', 'deal', 'volume', 'price', 'comment')}


def propias(mt5, identidad):
    cuenta_demo(mt5, identidad)
    p, o = posiciones_y_ordenes(mt5)
    propias = [x for x in p if x.symbol == SIMBOLO and x.magic == MAGIC]
    exigir(len(propias) <= 1, 'Más de una posición de prueba; revisión manual necesaria')
    return propias, o


def reconciliar(mt5, identidad, informe):
    """Sólo cierra una posición inequívocamente identificada como propia.
    No reintenta automáticamente solicitudes de resultado incierto.
    """
    p, o = propias(mt5, identidad)
    if o:
        informe['ordenes_activas_detectadas'] = len(o)
    if not p:
        return
    pos = p[0]
    informe['ticket_posicion'] = int(pos.ticket)
    cuenta_demo(mt5, identidad, comerciar=True)
    bid, ask, _ = tick_valido(mt5)
    info = mt5.symbol_info(SIMBOLO)
    exigir(info is not None and int(info.filling_mode) & 1, 'FOK no disponible para cerrar')
    es_compra = pos.type == mt5.POSITION_TYPE_BUY
    req = dict(action=mt5.TRADE_ACTION_DEAL, symbol=SIMBOLO,
               position=int(pos.ticket), volume=float(pos.volume),
               type=mt5.ORDER_TYPE_SELL if es_compra else mt5.ORDER_TYPE_BUY,
               price=bid if es_compra else ask, deviation=max(1, int(.10/info.point)),
               magic=MAGIC, comment='AGT demo close', type_time=mt5.ORDER_TIME_GTC,
               type_filling=mt5.ORDER_FILLING_FOK)
    # Confirmar que la posición sigue siendo la misma y no cambió la cuenta.
    cuenta_demo(mt5, identidad, comerciar=True)
    actual = mt5.positions_get(ticket=int(pos.ticket))
    exigir(actual is not None, 'No se pudo verificar el ticket antes de cerrar')
    if not actual:
        return  # Puede haberse cerrado por SL/TP.
    exigir(len(actual)==1 and actual[0].magic==MAGIC and actual[0].symbol==SIMBOLO and
           abs(actual[0].volume-pos.volume)<1e-9 and actual[0].type==pos.type,
           'La posición cambió; se cancela cierre automático')
    informe['cierre'] = resumen_respuesta(mt5.order_send(req))


def ejecutar_prueba(mt5, cliente, modelo, carpeta, ejecutar_demo=False):
    """Consulta OpenAI una vez y comprueba MT5. Por defecto NO envía órdenes.
    ejecutar_demo=True permite UNA prueba BUY DEMO con cierre automático.
    No ejecutar junto con el recolector ni la interfaz.
    """
    carpeta = Path(carpeta) / 'pruebas_integracion'
    carpeta.mkdir(parents=True, exist_ok=True)
    ruta = carpeta / (datetime.now(timezone.utc).strftime('%Y%m%d_%H%M%S_') + uuid.uuid4().hex[:8] + '.json')
    bloqueo = carpeta / 'intento_demo_unico.lock'
    informe = {'inicio_utc': utc(), 'modo': 'CICLO_DEMO' if ejecutar_demo else 'SOLO_VERIFICACION',
               'simbolo': SIMBOLO, 'estado': 'INICIADO', 'envio_orden_intentado': False}
    identidad = None
    posible_envio = False
    try:
        exigir(mt5.initialize(), 'No se pudo inicializar MT5')
        c, identidad = cuenta_demo(mt5)
        exigir(mt5.symbol_select(SIMBOLO, True), 'Símbolo no seleccionable')
        bid, ask, edad = tick_valido(mt5)
        informe['conexion_mt5'] = {'estado': 'OK', 'servidor': str(c.server), 'cuenta': 'DEMO',
                                   'bid': bid, 'ask': ask, 'edad_tick_s': edad}
        # Consulta de conectividad, no se envían datos personales ni de la cuenta.
        try:
            r = cliente.responses.create(model=modelo, input='Responde únicamente OK',
                                         max_output_tokens=32, store=False)
            exigir(r.status == 'completed' and r.output_text.strip().upper() == 'OK', 'Respuesta API inesperada')
            informe['openai'] = {'estado': 'OK', 'modelo': modelo,
                                 'tokens_entrada': r.usage.input_tokens if r.usage else None,
                                 'tokens_salida': r.usage.output_tokens if r.usage else None}
        except Exception as e:
            informe['openai'] = {'estado': 'ERROR', 'tipo': type(e).__name__,
                                 'status_code': getattr(e, 'status_code', None)}
            raise RuntimeError('Consulta OpenAI no confirmada; no se enviarán órdenes') from None
        req, informe['preflight'] = preparar(mt5, identidad)
        informe['estado'] = 'VERIFICADO_SIN_ORDENES'
        if ejecutar_demo:
            # No se permite repetir un intento sin revisión consciente del archivo lock.
            exigir(not bloqueo.exists(), 'Ya existe un intento DEMO; revisar MT5 antes de repetir')
            print('Cuenta Exness DEMO verificada. Se probará una compra de 0.01 lotes, NO una estrategia.')
            print('El sistema intentará cerrarla automáticamente después de 10 segundos.')
            exigir(input('Para autorizar escribe exactamente EJECUTAR DEMO: ').strip() == 'EJECUTAR DEMO',
                   'Prueba no autorizada')
            req, informe['preflight'] = preparar(mt5, identidad)
            with bloqueo.open('x', encoding='utf-8') as f:
                f.write(str(ruta.name))
            cuenta_demo(mt5, identidad, comerciar=True)
            vacia(mt5)
            informe['envio_orden_intentado'] = True
            informe['estado'] = 'ENVIO_PENDIENTE_DE_CONCILIACION'
            guardar(ruta, informe)
            posible_envio = True
            res = mt5.order_send(req)
            informe['apertura'] = resumen_respuesta(res)
            guardar(ruta, informe)
            # Nunca repetir la apertura. Esperar brevemente la actualización del servidor.
            fin = time.monotonic() + 10
            while time.monotonic() < fin:
                p, o = propias(mt5, identidad)
                if p:
                    pos = p[0]
                    informe['ticket_posicion'] = int(pos.ticket)
                    informe['identificador_posicion'] = int(pos.identifier)
                    if not (pos.sl > 0 and pos.tp > 0):
                        informe['aviso'] = 'Protecciones no confirmadas; cierre inmediato'
                        break
                time.sleep(.5)
    except KeyboardInterrupt:
        informe['estado'] = 'INTERRUMPIDO'
    except Exception as e:
        informe['estado'] = 'ERROR_O_BLOQUEADO'
        informe['error'] = str(e) if isinstance(e, RuntimeError) else type(e).__name__
    finally:
        if posible_envio:
            # Intentar cerrar incluso si falló la respuesta de apertura o hubo Ctrl+C.
            try:
                reconciliar(mt5, identidad, informe)
                time.sleep(1)
                p, o = propias(mt5, identidad)
                informe['posiciones_propias_restantes'] = len(p)
                informe['ordenes_activas_restantes'] = len(o)
                # Confirmar apertura y cierre con historial de negocios del servidor.
                pid = informe.get('identificador_posicion') or informe.get('ticket_posicion')
                if not pid:
                    pid = (informe.get('apertura') or {}).get('order')
                deals = mt5.history_deals_get(position=int(pid)) if pid else None
                entradas = [d for d in (deals or []) if d.symbol==SIMBOLO and d.magic==MAGIC and d.entry==mt5.DEAL_ENTRY_IN]
                salidas = [d for d in (deals or []) if d.symbol==SIMBOLO and d.entry==mt5.DEAL_ENTRY_OUT]
                volumen_in = sum(float(d.volume) for d in entradas)
                volumen_out = sum(float(d.volume) for d in salidas)
                informe['historial'] = {'entradas': len(entradas), 'salidas': len(salidas),
                                         'volumen_entrada': volumen_in, 'volumen_salida': volumen_out}
                if not p and not o and volumen_in > 0 and abs(volumen_in-volumen_out)<1e-9:
                    informe['estado'] = 'CICLO_DEMO_CONFIRMADO'
                    informe['resultado_neto_usd'] = sum(float(getattr(d,k,0)) for d in (deals or []) for k in ('profit','commission','swap','fee'))
                else:
                    informe['estado'] = 'REVISAR_MT5_MANUALMENTE'
            except (Exception, KeyboardInterrupt) as e:
                informe['estado'] = 'REVISAR_MT5_MANUALMENTE'
                informe['error_conciliacion'] = str(e) if isinstance(e, RuntimeError) else type(e).__name__
        informe['fin_utc'] = utc()
        guardar(ruta, informe)
        print('Estado:', informe['estado'])
        print('Informe:', ruta.resolve())
        if informe['estado'] == 'REVISAR_MT5_MANUALMENTE':
            print('ATENCIÓN: comprueba ahora posiciones y órdenes en MT5 DEMO; no repitas la prueba.')
    return informe
