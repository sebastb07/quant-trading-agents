"""AI Gold Trader - interfaz de escritorio para PAPER TRADING.
Importar exportar_motor en el notebook; ejecutar este archivo en una terminal.
No envía órdenes a MT5. Los precios son de MT5; las posiciones son virtuales.
"""
from pathlib import Path
import inspect
import ast
import shutil
import pprint
import textwrap
import json
import os
import sys
import time
import math
import queue
import threading
import contextlib
from collections import Counter

FUNCIONES = [
    'calcular_indicadores', 'analizar_temporalidad', 'detectar_estructura',
    'detectar_zonas', 'convertir_json', 'actualizar_mercado',
    'construir_contexto_optimizado', 'calcular_plan_virtual',
    'abrir_posicion_virtual', 'monitorear_posicion_virtual',
    'obtener_decision_ia', 'obtener_tick_valido', 'ejecutar_ciclo_paper',
    'serializar_estado', 'guardar_estado_bot', 'cargar_estado_bot',
    'verificar_cambio_dia', 'obtener_ultima_vela_m5', 'ejecutar_paso_autonomo',
]
CONSTANTES = ['SIMBOLO', 'temporalidades', 'CONFIG_RIESGO', 'CONFIG_AUTONOMIA',
              'INSTRUCCIONES_DECISION', 'ESQUEMA_DECISION', 'MODELO_IA']


def exportar_motor(ns, carpeta=None):
    """Exporta solamente definiciones/configuración; no ejecuta ni entrena nada."""
    root = Path(carpeta or Path(__file__).resolve().parent).resolve()
    requeridos = FUNCIONES + CONSTANTES + ['df_backtesting', 'estado_bot', 'ARCHIVO_ESTADO']
    faltan = [n for n in requeridos if n not in ns]
    if faltan:
        raise RuntimeError('Faltan definiciones del notebook: ' + ', '.join(faltan))
    if ns['CONFIG_RIESGO'].get('ejecucion_real') is not False:
        raise RuntimeError('Solo se admite PAPER TRADING')
    estado_path = Path(ns['ARCHIVO_ESTADO']).resolve()
    if not estado_path.is_file():
        raise RuntimeError('Primero guarda el estado con el chunk 66.')
    if estado_path != (root / 'datos_bot' / 'estado_bot.json').resolve():
        raise RuntimeError('La carpeta seleccionada debe ser la del proyecto y su estado actual: ' + str(estado_path.parent.parent))
    guardado = json.loads(estado_path.read_text(encoding='utf-8'))
    if guardado.get('modo') != 'PAPER_TRADING':
        raise RuntimeError('El archivo de estado no corresponde a PAPER TRADING')
    cabecera = '''# Motor exportado desde el notebook; solo simulación local.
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

'''
    piezas = [cabecera]
    for nombre in CONSTANTES:
        valor = ns[nombre]
        if nombre == 'temporalidades':
            valor = {str(k): int(v) for k, v in valor.items()}
        piezas.append(nombre + ' = ' + pprint.pformat(valor, width=100, sort_dicts=False) + '\n\n')
    bt = ns['df_backtesting'].to_json(orient='records', double_precision=10)
    piezas.append('df_backtesting = pd.read_json(StringIO(' + repr(bt) + '), orient="records")\n\n')
    for nombre in FUNCIONES:
        try:
            fuente = textwrap.dedent(inspect.getsource(ns[nombre])).strip()
        except (OSError, TypeError) as e:
            raise RuntimeError(f'No pude recuperar el código de {nombre}. Ejecuta su celda de definición y vuelve a exportar.') from e
        # Esta exportación usa las funciones de lectura/simulación ya definidas.
        if 'order_send' in fuente:
            raise RuntimeError('Función incompatible con modo paper: ' + nombre)
        piezas.append(fuente + '\n\n')
    piezas.append('''def inicializar_estado():
    if CONFIG_RIESGO.get('ejecucion_real') is not False:
        raise RuntimeError('Solo PAPER TRADING')
    if not ARCHIVO_ESTADO.is_file():
        raise RuntimeError('No se encontró el historial persistente. No se creará un saldo nuevo automáticamente.')
    cargar_estado_bot()
    estado_bot.setdefault('intentos_ia_dia', estado_bot['consultas_ia'])
    estado_bot.setdefault('ultima_vela_intentada', None)
''')
    codigo = ''.join(piezas)
    compile(codigo, 'motor_gold.py', 'exec')
    root.mkdir(parents=True, exist_ok=True)
    destino = root / 'motor_gold.py'
    temporal = root / 'motor_gold.py.tmp'
    temporal.write_text(codigo, encoding='utf-8')
    temporal.replace(destino)
    print('Motor exportado:', destino)
    print('Estado existente:', estado_path)
    print('No se exportó la API Key ni se realizaron consultas a OpenAI.')
    return destino


# Cambia solamente dos validaciones del motor exportado, sin tocar el estado.
TOLERANCIA_FUTURO_S = 2.0

def actualizar_motor_temporal(carpeta=None):
    root = Path(carpeta or Path(__file__).resolve().parent).resolve()
    ruta = root / 'motor_gold.py'
    texto = ruta.read_text(encoding='utf-8')
    arbol = ast.parse(texto)
    lineas = texto.splitlines(keepends=True)
    cambios = 0
    for nombre, limite in [('obtener_tick_valido', 30), ('actualizar_mercado', 120)]:
        funciones = [n for n in arbol.body if isinstance(n, ast.FunctionDef) and n.name == nombre]
        if len(funciones) != 1:
            raise RuntimeError(f'No se encontró exactamente una función {nombre}; no se modificó el motor.')
        fn = funciones[0]
        anterior = f'if not 0 <= antiguedad <= {limite}:'
        nuevo = f'if not -2 <= antiguedad <= {limite}:'
        hallados = [i for i in range(fn.lineno-1, fn.end_lineno) if lineas[i].strip() in (anterior, nuevo)]
        if len(hallados) != 1:
            raise RuntimeError(f'Validación inesperada en {nombre}; no se modificó el motor.')
        i = hallados[0]
        if anterior in lineas[i]:
            lineas[i] = lineas[i].replace(anterior, nuevo)
            cambios += 1
    if not cambios:
        print('Motor ya actualizado; no se modificaron archivos.')
        return ruta
    codigo = ''.join(lineas)
    compile(codigo, str(ruta), 'exec')
    respaldo = root / 'motor_gold_antes_v13.py.bak'
    if not respaldo.exists():
        shutil.copy2(ruta, respaldo)
    temporal = ruta.with_suffix('.py.tmp')
    temporal.write_text(codigo, encoding='utf-8')
    temporal.replace(ruta)
    print('Motor actualizado:', ruta)
    print('Validaciones modificadas:', cambios)
    print('Respaldo:', respaldo)
    print('Historial y saldo sin cambios. Sin consultas a OpenAI.')
    return ruta


class RegistroCola:
    def __init__(self, cola):
        self.cola = cola
    def write(self, txt):
        if txt:
            self.cola.put(('log', txt))
        return len(txt)
    def flush(self):
        pass


def snapshot(m):
    e = m.estado_bot
    pos = e.get('posicion_abierta')
    historial = e.get('historial', [])
    decisiones = e.get('decisiones', [])
    ultima = decisiones[-1] if decisiones else {}
    respuesta = ultima.get('respuesta_ia') or {}
    ent, sal = int(e.get('tokens_entrada', 0)), int(e.get('tokens_salida', 0))
    costo = (ent * .40 + sal * 1.60) / 1e6 if m.MODELO_IA in ('gpt-4.1-mini', 'gpt-4.1-mini-2025-04-14') else None
    return dict(saldo=float(e['saldo']), resultado=float(e['saldo']-e['saldo_inicial']),
                n_ops=len(historial), n_dec=len(decisiones), tokens=ent+sal,
                costo=costo, intentos=e.get('intentos_ia_dia', 0),
                decision=respuesta.get('decision', 'SIN ANÁLISIS'),
                justificacion=respuesta.get('justificacion', ''),
                incertidumbre=respuesta.get('incertidumbre', 'N/D'),
                gestor=ultima.get('resultado_gestor', 'N/D'),
                posicion=dict(pos) if pos else None,
                historial=[dict(x) for x in historial[-100:]],
                decisiones=[dict(x) for x in decisiones[-100:]])


def verificar_tick_detallado(m, registrar, reloj=None):
    """Tolerancia futura de 2 s; registra el mismo tick incluso si se rechaza."""
    terminal = m.mt5.terminal_info()
    cuenta = m.mt5.account_info()
    def fallo(motivo):
        registrar(motivo, None)
        raise RuntimeError(motivo)
    if terminal is None or not terminal.connected:
        fallo('MT5 DESCONECTADO')
    if cuenta is None:
        fallo('CUENTA NO DISPONIBLE')
    if cuenta.trade_mode != m.mt5.ACCOUNT_TRADE_MODE_DEMO:
        fallo('CUENTA NO DEMO')
    tick = m.mt5.symbol_info_tick(m.SIMBOLO)
    ahora = reloj() if reloj else m.pd.Timestamp.now(tz='America/Bogota')
    if tick is None:
        fallo('COTIZACION NO DISPONIBLE')
    bid, ask = float(tick.bid), float(tick.ask)
    if not math.isfinite(bid) or not math.isfinite(ask) or bid <= 0 or ask < bid or tick.time <= 0:
        fallo('COTIZACION INVALIDA')
    fecha = m.pd.to_datetime(tick.time, unit='s', utc=True).tz_convert('America/Bogota')
    edad = (ahora - fecha).total_seconds()
    ms = getattr(tick, 'time_msc', 0)
    edad_ms = None
    if ms and ms > 0:
        fecha_ms = m.pd.to_datetime(ms, unit='ms', utc=True).tz_convert('America/Bogota')
        edad_ms = (ahora - fecha_ms).total_seconds()
    motivo = ('TICK FUTURO (>2 s)' if edad < -TOLERANCIA_FUTURO_S else
              'TICK ANTIGUO (>30 s)' if edad > 30 else
              'CORRECTO (TOLERANCIA)' if edad < 0 else 'CORRECTO')
    registro = dict(hora=ahora.isoformat(), fecha_tick=fecha.isoformat(), edad_s=edad,
                    edad_msc_s=edad_ms, bid=bid, ask=ask, time_msc=ms)
    registrar(motivo, registro)
    if motivo not in ('CORRECTO', 'CORRECTO (TOLERANCIA)'):
        raise RuntimeError(f'{motivo}: edad={edad:+.3f} s')
    return dict(bid=bid, ask=ask, spread=ask-bid, fecha_tick=fecha.isoformat())


def instrumentar_ticks(m, cola):
    original = m.obtener_tick_valido
    conteo = Counter()
    muestras = {}
    ultimo_log = {}
    def registrar(motivo, registro):
        conteo[motivo] += 1
        if registro is not None:
            # Estadísticas de memoria constante incluso en sesiones largas.
            datos = muestras.setdefault(motivo, {'min': float('inf'), 'max': -float('inf'),
                                                  'min_ms': float('inf'), 'max_ms': -float('inf')})
            edad = registro['edad_s']
            datos['min'] = min(datos['min'], edad)
            datos['max'] = max(datos['max'], edad)
            edad_ms = registro['edad_msc_s']
            if edad_ms is not None:
                datos['min_ms'] = min(datos['min_ms'], edad_ms)
                datos['max_ms'] = max(datos['max_ms'], edad_ms)
        ahora = time.monotonic()
        if motivo not in ('CORRECTO', 'CORRECTO (TOLERANCIA)') and (motivo not in ultimo_log or ahora - ultimo_log[motivo] >= 15):
            ultimo_log[motivo] = ahora
            detalle = ''
            if registro is not None:
                edad_ms = registro['edad_msc_s']
                detalle = (f" | edad={registro['edad_s']:+.3f} s | edad_msc="
                           + (f'{edad_ms:+.3f} s' if edad_ms is not None else 'N/D')
                           + f" | PC={registro['hora']} | tick={registro['fecha_tick']}")
            cola.put(('log', '[MT5] ' + time.strftime('%H:%M:%S') + ' | ' + motivo + detalle + '\n'))
    def verificar():
        return verificar_tick_detallado(m, registrar)
    m.obtener_tick_valido = verificar
    return original, conteo, muestras


def resumen_ticks(cola, conteo, muestras):
    cola.put(('log', '\nRESUMEN COTIZACIONES V1.3 (llamadas, no ticks únicos)\n'))
    for motivo, cantidad in conteo.items():
        cola.put(('log', f'{motivo}: {cantidad}\n'))
        datos = muestras.get(motivo)
        if datos:
            cola.put(('log', f"  Edad exacta de validación (s): min={datos['min']:+.3f}, max={datos['max']:+.3f}\n"))
            if math.isfinite(datos['min_ms']):
                cola.put(('log', f"  Edad con time_msc (s): min={datos['min_ms']:+.3f}, max={datos['max_ms']:+.3f}\n"))
    aceptadas = conteo['CORRECTO'] + conteo['CORRECTO (TOLERANCIA)']
    cola.put(('log', f'Aceptadas: {aceptadas} | Rechazadas: {sum(conteo.values())-aceptadas}\n'))
    cola.put(('log', f'Total de comprobaciones: {sum(conteo.values())}\n'))


def diagnosticar_sesion(m, cola, parar, segundos=120):
    original, conteo, muestras = instrumentar_ticks(m, cola)
    inicio = time.monotonic()
    ultimo_grafico = -5.0
    try:
        cola.put(('log', '\nDIAGNÓSTICO MT5 V1.3 — sin consultas IA ni operaciones.\n'))
        cola.put(('status', 'DIAGNÓSTICO MT5'))
        while not parar.is_set() and time.monotonic() - inicio < segundos:
            try:
                tick = m.obtener_tick_valido()
                ahora = time.monotonic() - inicio
                if ahora - ultimo_grafico >= 5:
                    ultimo_grafico = ahora
                    velas = m.mt5.copy_rates_from_pos(m.SIMBOLO, m.mt5.TIMEFRAME_M5, 1, 50)
                    barras = [] if velas is None else [tuple(float(v[k]) for k in ('open','high','low','close')) for v in velas]
                    cola.put(('chart', (tick, barras)))
            except RuntimeError:
                pass
            parar.wait(1.0)
    except Exception as exc:
        cola.put(('error', f'{type(exc).__name__}: {exc}'))
    finally:
        m.obtener_tick_valido = original
        resumen_ticks(cola, conteo, muestras)
        cola.put(('log', 'Diagnóstico terminado. No se consultó OpenAI ni se modificó el estado.\n'))
        cola.put(('finished', bool(m.estado_bot['posicion_abierta'])))


def ejecutar_sesion(m, cola, parar, minutos, max_intentos):
    """Un único hilo de trabajo; no toca widgets de Tkinter."""
    inicio = time.monotonic()
    intentos = 0
    ultimo = None
    ultimo_grafico = 0.0
    original_abrir = m.abrir_posicion_virtual
    def abrir_si_activo(plan):
        if parar.is_set() or time.monotonic() - inicio >= minutos * 60:
            print('Apertura virtual cancelada: sesión detenida o vencida')
            return False
        return original_abrir(plan)
    m.abrir_posicion_virtual = abrir_si_activo
    original_tick, conteo_ticks, muestras_ticks = instrumentar_ticks(m, cola)
    try:
        with contextlib.redirect_stdout(RegistroCola(cola)):
            while not parar.is_set() and time.monotonic() - inicio < minutos * 60:
                cuenta = m.mt5.account_info()
                if cuenta is not None and cuenta.trade_mode != m.mt5.ACCOUNT_TRADE_MODE_DEMO:
                    raise RuntimeError('Cuenta no DEMO detectada; sesión detenida')
                m.verificar_cambio_dia()
                antes = m.estado_bot['intentos_ia_dia']
                resultado = m.ejecutar_paso_autonomo(permitir_consulta=intentos < max_intentos)
                intentos += max(0, m.estado_bot['intentos_ia_dia'] - antes)
                if resultado != ultimo:
                    cola.put(('status', str(resultado)))
                    print('[' + time.strftime('%H:%M:%S') + '] ' + str(resultado))
                    ultimo = resultado
                cola.put(('snapshot', snapshot(m)))
                ahora = time.monotonic()
                if ahora - ultimo_grafico >= 5:
                    ultimo_grafico = ahora
                    try:
                        tick = m.obtener_tick_valido()
                        velas = m.mt5.copy_rates_from_pos(m.SIMBOLO, m.mt5.TIMEFRAME_M5, 1, 50)
                        barras = [] if velas is None else [tuple(float(v[k]) for k in ('open','high','low','close')) for v in velas]
                        cola.put(('chart', (tick, barras)))
                    except RuntimeError:
                        cola.put(('chart', (None, [])))
                if intentos >= max_intentos and m.estado_bot['posicion_abierta'] is None:
                    print('Presupuesto de sesión alcanzado')
                    break
                parar.wait(max(.2, float(m.CONFIG_AUTONOMIA['intervalo_segundos'])))
    except Exception as exc:
        cola.put(('error', f'{type(exc).__name__}: {exc}'))
    finally:
        m.abrir_posicion_virtual = original_abrir
        m.obtener_tick_valido = original_tick
        resumen_ticks(cola, conteo_ticks, muestras_ticks)
        try:
            m.guardar_estado_bot()
            cola.put(('log', '\nEstado guardado. Intentos en sesión: ' + str(intentos) + '\n'))
        except Exception as exc:
            cola.put(('error', 'Error guardando estado: ' + str(exc)))
        cola.put(('snapshot', snapshot(m)))
        cola.put(('finished', bool(m.estado_bot['posicion_abierta'])))


def main():
    import tkinter as tk
    from tkinter import ttk, messagebox, simpledialog
    import motor_gold as m
    root = tk.Tk()
    root.title('AI Gold Trader | Research Terminal V1.3')
    root.geometry('1200x800')
    root.minsize(850, 650)
    root.configure(bg='#101722')
    root.withdraw()
    # Evitar dos instancias de esta aplicación (el notebook debe estar detenido).
    lock = None
    if os.name == 'nt':
        import msvcrt
        m.CARPETA_BOT.mkdir(parents=True, exist_ok=True)
        lock = open(m.CARPETA_BOT / 'interfaz.lock', 'a+b')
        lock.seek(0, 2)
        if lock.tell() == 0:
            lock.write(b'0'); lock.flush()
        lock.seek(0)
        try:
            msvcrt.locking(lock.fileno(), msvcrt.LK_NBLCK, 1)
        except OSError:
            messagebox.showerror('AI Gold Trader', 'Ya hay otra instancia de la aplicación abierta.')
            lock.close(); root.destroy(); return
    try:
        for funcion, limite in [(m.obtener_tick_valido, 30), (m.actualizar_mercado, 120)]:
            if f'if not -2 <= antiguedad <= {limite}:' not in inspect.getsource(funcion):
                raise RuntimeError('Primero ejecuta actualizar_motor_temporal desde el notebook (chunk 76).')
        m.inicializar_estado()
        if not m.mt5.initialize():
            raise RuntimeError('MT5: ' + str(m.mt5.last_error()))
        cuenta = m.mt5.account_info()
        if cuenta is None or cuenta.trade_mode != m.mt5.ACCOUNT_TRADE_MODE_DEMO:
            raise RuntimeError('Abre la cuenta DEMO de Exness en MT5 antes de iniciar.')
        if 'exness' not in str(cuenta.company).lower():
            raise RuntimeError('La cuenta conectada no parece pertenecer a Exness.')
        if not m.mt5.symbol_select(m.SIMBOLO, True):
            raise RuntimeError('No se pudo seleccionar el símbolo ' + m.SIMBOLO)
        clave = os.environ.get('OPENAI_API_KEY') or simpledialog.askstring('AI Gold Trader', 'Introduce tu API Key de OpenAI (no se guardará en archivos):', show='*', parent=root)
        if not clave:
            return
        m.cliente = m.OpenAI(api_key=clave, timeout=30.0, max_retries=0)
        del clave
        root.deiconify()
        style = ttk.Style(root)
        style.theme_use('clam')
        bg, panel, fg, muted, gold, green = '#101722', '#1b2837', '#e8edf5', '#a4b2c5', '#e6c173', '#60cda2'
        style.configure('TNotebook', background=bg, borderwidth=0)
        style.configure('TNotebook.Tab', background=panel, foreground=fg, padding=(15, 8))
        style.map('TNotebook.Tab', background=[('selected','#32465c')], foreground=[('selected',gold)])
        style.configure('Treeview', background=panel, fieldbackground=panel, foreground=fg, rowheight=27, borderwidth=0)
        style.configure('Treeview.Heading', background='#304055', foreground=fg)
        style.map('Treeview', background=[('selected','#355575')])
        cola = queue.Queue(); parar = threading.Event(); hilo = None; cerrando = False
        labels = {}; ultimo_snapshot = None

        def label(parent, text='', size=11, color=fg, bold=False, **kwargs):
            return tk.Label(parent, text=text, font=('Segoe UI', size, 'bold' if bold else 'normal'), fg=color, bg=kwargs.pop('bg', panel), **kwargs)
        def textbox(parent, height=8):
            w = tk.Text(parent, height=height, bg=panel, fg=fg, insertbackground=fg, relief='flat', wrap='word', font=('Segoe UI', 10), padx=12, pady=10)
            w.configure(state='disabled'); return w
        def escribir(w, texto, append=False):
            w.configure(state='normal')
            if not append: w.delete('1.0','end')
            w.insert('end', texto)
            if append:
                n = int(w.index('end-1c').split('.')[0])
                if n > 1000: w.delete('1.0', f'{n-900}.0')
                w.see('end')
            w.configure(state='disabled')
        def tree(parent, cols):
            f = tk.Frame(parent, bg=bg); f.pack(fill='both', expand=True, padx=12, pady=10)
            t = ttk.Treeview(f, columns=cols, show='headings')
            for c in cols: t.heading(c, text=c); t.column(c, width=120, minwidth=70, anchor='center')
            sy=ttk.Scrollbar(f, orient='vertical', command=t.yview); sx=ttk.Scrollbar(f, orient='horizontal', command=t.xview)
            t.configure(yscrollcommand=sy.set, xscrollcommand=sx.set)
            f.rowconfigure(0,weight=1); f.columnconfigure(0,weight=1)
            t.grid(row=0,column=0,sticky='nsew'); sy.grid(row=0,column=1,sticky='ns'); sx.grid(row=1,column=0,sticky='ew')
            return t
        def reemplazar(t, filas):
            t.delete(*t.get_children())
            for f in filas: t.insert('', 'end', values=f)

        header = tk.Frame(root, bg=bg); header.pack(fill='x', padx=22, pady=(15,10))
        label(header,'AI GOLD TRADER',23,gold,True,bg=bg).pack(side='left')
        label(header, 'PAPER TRADING  /  XAUUSDm  /  Exness MT5',11,muted,bg=bg).pack(side='right')
        controles = tk.Frame(root,bg=panel); controles.pack(fill='x',padx=22,pady=(0,10))
        label(controles,'Minutos').pack(side='left',padx=(12,4)); minutos_var=tk.StringVar(value='15')
        e_min=ttk.Entry(controles,textvariable=minutos_var,width=7); e_min.pack(side='left',pady=10)
        label(controles,'Máx. consultas').pack(side='left',padx=(15,4)); intentos_var=tk.StringVar(value='3')
        e_int=ttk.Entry(controles,textvariable=intentos_var,width=6); e_int.pack(side='left')
        estado_label=label(controles,'DETENIDO',11,muted,True); estado_label.pack(side='right',padx=12)
        def activar():
            nonlocal hilo
            if hilo is not None and hilo.is_alive(): return
            try:
                minutos = int(minutos_var.get()); intentos = int(intentos_var.get())
                if not 1 <= minutos <= 480 or not 1 <= intentos <= int(m.CONFIG_AUTONOMIA['max_intentos_ia_diarios']): raise ValueError
            except ValueError:
                messagebox.showwarning('Parámetros','Usa 1–480 minutos y entre 1 y el máximo diario de consultas.'); return
            parar.clear(); inicio_btn.config(state='disabled'); diagnostico_btn.config(state='disabled'); stop_btn.config(state='normal'); e_min.config(state='disabled'); e_int.config(state='disabled')
            estado_label.config(text='ACTIVO',fg=green); hilo=threading.Thread(target=ejecutar_sesion,args=(m,cola,parar,minutos,intentos),daemon=False); hilo.start()
        def activar_diagnostico():
            nonlocal hilo
            if hilo is not None and hilo.is_alive(): return
            parar.clear(); inicio_btn.config(state='disabled'); diagnostico_btn.config(state='disabled'); stop_btn.config(state='normal'); e_min.config(state='disabled'); e_int.config(state='disabled')
            estado_label.config(text='DIAGNÓSTICO MT5',fg=gold)
            hilo=threading.Thread(target=diagnosticar_sesion,args=(m,cola,parar),daemon=False); hilo.start()
        def detener():
            parar.set(); estado_label.config(text='DETENIENDO…',fg=gold); stop_btn.config(state='disabled')
        inicio_btn=tk.Button(controles,text='▶ ACTIVAR',bg='#227455',fg='white',activebackground='#318665',relief='flat',font=('Segoe UI',10,'bold'),command=activar,padx=15); inicio_btn.pack(side='left',padx=(18,6),pady=8)
        stop_btn=tk.Button(controles,text='■ DETENER',bg='#8e4148',fg='white',relief='flat',font=('Segoe UI',10,'bold'),command=detener,state='disabled',padx=15); stop_btn.pack(side='left',padx=4,pady=8)
        diagnostico_btn=tk.Button(controles,text='DIAGNÓSTICO',bg='#304055',fg='white',relief='flat',font=('Segoe UI',10,'bold'),command=activar_diagnostico,padx=10); diagnostico_btn.pack(side='left',padx=4,pady=8)
        tabs=ttk.Notebook(root); tabs.pack(fill='both',expand=True,padx=22,pady=(0,16))
        paginas={}
        for nombre in ('Principal','Decisiones','Historial','Riesgo y sistema','Registro'):
            frame=tk.Frame(tabs,bg=bg); tabs.add(frame,text=nombre); paginas[nombre]=frame
        principal=paginas['Principal']; fila=tk.Frame(principal,bg=bg); fila.pack(fill='x',pady=10)
        for i,(k,t) in enumerate([('saldo','Balance virtual'),('resultado','Resultado acumulado'),('n_ops','Operaciones cerradas'),('costo','Costo IA estimado')]):
            f=tk.Frame(fila,bg=panel); f.grid(row=0,column=i,sticky='ew',padx=4); fila.columnconfigure(i,weight=1)
            label(f,t,10,muted).pack(anchor='w',padx=12,pady=(10,0)); labels[k]=label(f,'—',20,gold if k=='saldo' else fg,True); labels[k].pack(anchor='w',padx=12,pady=(0,10))
        centro=tk.Frame(principal,bg=bg); centro.pack(fill='both',expand=True)
        centro.columnconfigure(0,weight=3); centro.columnconfigure(1,weight=2); centro.rowconfigure(0,weight=1)
        mercado=tk.Frame(centro,bg=panel); mercado.grid(row=0,column=0,sticky='nsew',padx=4,pady=4)
        precio_label=label(mercado,'XAUUSDm · M5 | sin cotización de esta sesión',11,gold,True,anchor='w'); precio_label.pack(fill='x',padx=12,pady=10)
        canvas=tk.Canvas(mercado,bg=panel,highlightthickness=0,height=250); canvas.pack(fill='both',expand=True,padx=8,pady=4)
        chart_cache=(None,[])
        def pintar():
            canvas.delete('all'); w=max(canvas.winfo_width(),200); h=max(canvas.winfo_height(),140); tick,barras=chart_cache
            if not barras:
                canvas.create_text(w/2,h/2,text='Sin datos actualizados en esta sesión',fill=muted,font=('Segoe UI',11)); return
            top=max(b[1] for b in barras); bottom=min(b[2] for b in barras); rango=max(top-bottom,1e-8); left=8; right=w-65; span=max(right-left,50); alto=max(h-30,30)
            def y(p): return 10+(top-p)/rango*alto
            for j in range(5):
                p=top-rango*j/4; yy=y(p); canvas.create_line(left,yy,right,yy,fill='#314052',dash=(3,4)); canvas.create_text(right+5,yy,text=f'{p:.2f}',anchor='w',fill=muted,font=('Segoe UI',9))
            paso=span/len(barras)
            for i,(o,hi,lo,c) in enumerate(barras):
                x=left+(i+.5)*paso; color=green if c>=o else '#e36b73'; canvas.create_line(x,y(hi),x,y(lo),fill=color); canvas.create_rectangle(x-paso*.30,min(y(o),y(c)),x+paso*.30,max(min(y(o),y(c))+1,max(y(o),y(c))),fill=color,outline='')
        canvas.bind('<Configure>',lambda _: pintar())
        label(mercado,'Últimas 50 velas cerradas · se actualizan solo durante la sesión',9,muted).pack(pady=(0,8))
        analisis=tk.Frame(centro,bg=panel); analisis.grid(row=0,column=1,sticky='nsew',padx=4,pady=4)
        label(analisis,'INTELIGENCIA ARTIFICIAL',11,gold,True).pack(anchor='w',padx=12,pady=(12,2)); decision_label=label(analisis,'—',21,fg,True); decision_label.pack(anchor='w',padx=12)
        info_label=label(analisis,'',10,muted,anchor='w',justify='left',wraplength=340); info_label.pack(fill='x',padx=12)
        just=textbox(analisis,height=8); just.pack(fill='both',expand=True,padx=4,pady=6)
        posicion_label=label(principal,'Sin posición virtual',11,fg,anchor='w',justify='left',wraplength=1000); posicion_label.pack(fill='x',padx=4,pady=8,ipady=8,ipadx=10)
        d_tree=tree(paginas['Decisiones'],('Fecha Colombia','Decisión','Incertidumbre','Gestor'))
        d_text=textbox(paginas['Decisiones'],height=6); d_text.pack(fill='x',padx=12,pady=(0,10))
        h_tree=tree(paginas['Historial'],('Apertura','Dirección','Entrada','Cierre','Motivo','Resultado USD','Saldo'))
        riesgo=textbox(paginas['Riesgo y sistema'],height=20); riesgo.pack(fill='both',expand=True,padx=12,pady=10)
        log=textbox(paginas['Registro'],height=20); log.pack(fill='both',expand=True,padx=12,pady=10)
        def elegir_decision(_):
            seleccion=d_tree.selection()
            if not seleccion or not ultimo_snapshot: return
            idx=d_tree.index(seleccion[0]); lista=ultimo_snapshot['decisiones']
            if idx < len(lista):
                r=lista[idx].get('respuesta_ia',{}); escribir(d_text,json.dumps(r,ensure_ascii=False,indent=2))
        d_tree.bind('<<TreeviewSelect>>',elegir_decision)
        def mostrar(s):
            nonlocal ultimo_snapshot
            previo=ultimo_snapshot; ultimo_snapshot=s
            labels['saldo'].config(text=f"${s['saldo']:,.2f}"); labels['resultado'].config(text=f"${s['resultado']:+,.2f}",fg=green if s['resultado']>=0 else '#e36b73')
            labels['n_ops'].config(text=str(s['n_ops'])); labels['costo'].config(text='N/D' if s['costo'] is None else f"${s['costo']:.6f}")
            decision_label.config(text=s['decision'],fg={'BUY':green,'SELL':'#e36b73'}.get(s['decision'],gold)); info_label.config(text=f"Incertidumbre: {s['incertidumbre']} | Gestor: {s['gestor']}")
            if previo is None or previo['justificacion']!=s['justificacion']: escribir(just,s['justificacion'] or 'Aún no hay análisis.')
            p=s['posicion']; posicion_label.config(text='Sin posición virtual' if not p else f"Posición virtual {p['Direccion']} | Lote {p['Lotaje']} | Entrada {p['Entrada']:.3f} | SL {p['Stop Loss']:.3f} | TP {p['Take Profit']:.3f}")
            if previo is None or previo['decisiones']!=s['decisiones']:
                reemplazar(d_tree,[(str(x.get('fecha',''))[:19].replace('T',' '),x.get('respuesta_ia',{}).get('decision',''),x.get('respuesta_ia',{}).get('incertidumbre',''),x.get('resultado_gestor','')) for x in s['decisiones']])
            if previo is None or previo['historial']!=s['historial']:
                reemplazar(h_tree,[(str(x.get('Fecha apertura',''))[:19],x.get('Direccion',''),x.get('Entrada',''),x.get('Precio cierre',''),x.get('Motivo cierre',''),x.get('Resultado USD',''),x.get('Saldo posterior','')) for x in s['historial']])
            if previo is None or any(previo[k]!=s[k] for k in ('n_dec','tokens','intentos','costo')):
                escribir(riesgo,'MODO PAPER TRADING — SIN ÓRDENES A EXNESS\n\n'+ '\n'.join(f'{k}: {v}' for k,v in m.CONFIG_RIESGO.items()) + '\n\n' + '\n'.join(f'{k}: {v}' for k,v in m.CONFIG_AUTONOMIA.items())+f"\n\nModelo: {m.MODELO_IA}\nDecisiones: {s['n_dec']}\nTokens: {s['tokens']}\nIntentos hoy: {s['intentos']}\nEstado: {m.ARCHIVO_ESTADO}\n\nLas tarifas del modelo se estiman con la configuración anterior. Los costos pueden diferir.\nLos límites son experimentales, no garantías de pérdida máxima.")
        def revisar_cola():
            nonlocal chart_cache
            try:
                for _ in range(300):
                    tipo, valor=cola.get_nowait()
                    if tipo=='log': escribir(log,valor,True)
                    elif tipo=='snapshot': mostrar(valor)
                    elif tipo=='status': estado_label.config(text=str(valor)[:48],fg=gold if not parar.is_set() else muted)
                    elif tipo=='chart':
                        chart_cache=valor; tick,barras=valor
                        precio_label.config(text='XAUUSDm · M5 | sin cotización válida' if tick is None else f"XAUUSDm · M5 | BID {tick['bid']:.3f} · ASK {tick['ask']:.3f} | {str(tick['fecha_tick'])[11:19]}"); pintar()
                    elif tipo=='error': escribir(log,'\nERROR: '+valor+'\n',True); estado_label.config(text='ERROR',fg='#e36b73'); messagebox.showwarning('Sesión',valor)
                    elif tipo=='finished':
                        estado_label.config(text='DETENIDO · POSICIÓN SUSPENDIDA' if valor else 'DETENIDO',fg=gold if valor else muted); stop_btn.config(state='disabled'); e_min.config(state='normal'); e_int.config(state='normal');
                        precio_label.config(text='XAUUSDm · M5 | última sesión (sin actualización)')
                        if valor: escribir(log,'\nPosición virtual pendiente: no se monitorea con el sistema detenido.\n',True)
            except queue.Empty: pass
            if hilo is None or not hilo.is_alive():
                if cerrando: root.destroy(); return
                inicio_btn.config(state='normal'); diagnostico_btn.config(state='normal')
            root.after(150,revisar_cola)
        def cerrar():
            nonlocal cerrando
            if hilo is not None and hilo.is_alive():
                if not messagebox.askyesno('Detener sesión','¿Detener y cerrar? La consulta actual puede tardar en terminar. Las posiciones virtuales quedarán sin seguimiento.'): return
                cerrando=True; detener(); inicio_btn.config(state='disabled')
            else: root.destroy()
        root.protocol('WM_DELETE_WINDOW',cerrar)
        mostrar(snapshot(m)); root.after(150,revisar_cola); root.mainloop()
    except Exception as exc:
        messagebox.showerror('AI Gold Trader', f'{type(exc).__name__}: {exc}')
    finally:
        m.mt5.shutdown()
        if lock is not None: lock.close()
        try: root.destroy()
        except tk.TclError: pass

if __name__ == '__main__':
    main()
