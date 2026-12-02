"""AI Gold Trader 2.0 beta: una sesión integrada. Sólo Exness DEMO.
Modo inicial de solo lectura. No modifica V1.3 ni su historial.
"""
import json, math, time, threading, queue, traceback
from pathlib import Path
from datetime import datetime, timezone
from uuid import uuid4
import pandas as pd
from riesgo_gold_v2 import plan_riesgo, SIMBOLO
from fundamental_gold_v2 import (obtener_noticias_fed, obtener_calendario_economico,
    evaluar_alerta_economica, FECHA_VERIFICACION_BLS, INSTRUCCIONES_DECISION_V2, ESQUEMA_DECISION_V2)

CAPITAL_TOPE=1000.0
MAGIC=26120102
MAX_CONSULTAS=12
MAX_ENVIO_DIA=3
ZONA='America/Bogota'

def now(): return pd.Timestamp.now(tz=ZONA)
def require(ok,msg):
    if not ok: raise RuntimeError(msg)

def save(path, value):
    tmp=path.with_name(path.name+'.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2,allow_nan=False),encoding='utf-8')
    tmp.replace(path)

def demo(mt5, ident=None, trading=False):
    t,c=mt5.terminal_info(),mt5.account_info()
    require(t is not None and t.connected and c is not None,'MT5 no conectado')
    require(c.trade_mode==mt5.ACCOUNT_TRADE_MODE_DEMO and 'exness' in str(c.server).lower() and c.currency=='USD','Solo Exness DEMO USD')
    actual=(c.login,c.server)
    require(ident is None or actual==ident,'Cuenta cambió: detener y revisar MT5')
    if trading:
        require(t.trade_allowed and not t.tradeapi_disabled and c.trade_allowed and c.trade_expert,'Algo Trading/API no habilitado')
    return c,actual

def flat(mt5):
    p,o=mt5.positions_get(),mt5.orders_get()
    require(p is not None and o is not None,'No se pudo verificar posiciones/órdenes')
    require(not p and not o,'Cuenta no vacía: revisar MT5 antes de continuar')

def quote(mt5):
    tick=mt5.symbol_info_tick(SIMBOLO)
    require(tick is not None,'Sin tick')
    bid,ask=float(tick.bid),float(tick.ask)
    edad=time.time()-(getattr(tick,'time_msc',0) or tick.time*1000)/1000
    require(all(map(math.isfinite,(bid,ask,edad))) and 0<bid<=ask and -2<=edad<=30,'Tick inválido/desactualizado')
    return bid,ask,edad

def snapshot(motor,ident=None):
    m=motor.mt5
    c,ident=demo(m,ident)
    require(motor.SIMBOLO==SIMBOLO,'Símbolo incorrecto')
    datos,tick=motor.actualizar_mercado()
    c,_=demo(m,ident)
    bid,ask,edad=quote(m)
    info=m.symbol_info(SIMBOLO)
    require(info is not None,'No se obtuvo símbolo')
    atr=float(datos['M5']['ATR'].iloc[-1])
    planes=[plan_riesgo(m,c,info,bid,ask,atr,d) for d in ('BUY','SELL')]
    t=m.terminal_info()
    return datos,tick,{'permisos':{'algo_trading':bool(t.trade_allowed),'api_python':not bool(t.tradeapi_disabled),'trading_cuenta':bool(c.trade_allowed),'robots_cuenta':bool(c.trade_expert)},'balance':float(c.balance),'equity':float(c.equity),'bid':bid,'ask':ask,'edad_tick_s':edad,'atr_m5':atr,'planes':planes,'precios_m5':[float(x) for x in datos['M5']['close'].tail(60)]},ident

def consultar_fundamental():
    noticias,errores=obtener_noticias_fed()
    try:
        calendario=obtener_calendario_economico(dias=14); disponible=True; error=None
    except Exception as e:
        calendario=pd.DataFrame(); disponible=False; error=str(e)
    alerta=evaluar_alerta_economica(calendario,disponible)
    return {'fecha_consulta':now().isoformat(),'noticias_fed':json.loads(noticias.head(10).to_json(orient='records',date_format='iso')),'errores_fed':errores,'calendario_disponible':disponible,'calendario_en_tiempo_real':False,'fecha_verificacion_bls':FECHA_VERIFICACION_BLS.isoformat(),'error_calendario':error,'alerta':alerta,'eventos':json.loads(calendario.head(10).to_json(orient='records',date_format='iso')),'limitaciones':['Cobertura parcial, titulares FED, respaldo BLS manual, sin consenso ni resultados en vivo']}

def validar_decision(d):
    require(isinstance(d,dict) and set(d)==set(ESQUEMA_DECISION_V2['required']),'Respuesta IA incompleta')
    for k,p in ESQUEMA_DECISION_V2['properties'].items():
        v=d[k]
        if 'enum' in p: require(v in p['enum'],'Respuesta IA fuera del esquema')
        elif p['type']=='string': require(isinstance(v,str),'Respuesta IA inválida')
        else: require(isinstance(v,list) and all(isinstance(i,str) for i in v),'Respuesta IA inválida')

def filtro_decision(d,fundamental):
    if d['decision']=='WAIT': return 'La IA eligió WAIT'
    if d['incertidumbre']=='ALTA': return 'Incertidumbre alta'
    if {'BUY':'ALCISTA','SELL':'BAJISTA'}.get(d['decision'])!=d['sesgo_direccional']: return 'Sesgo y decisión incompatibles'
    if not fundamental['calendario_disponible']: return 'Calendario vencido/no disponible'
    if fundamental['alerta']['Estado']!='NORMAL': return 'Alerta económica activa'
    if fundamental['errores_fed']: return 'Fuentes FED incompletas'
    return None

def respuesta_mt5(r):
    return None if r is None else {k:getattr(r,k,None) for k in ('retcode','order','deal','volume','price','comment')}

def riesgo_diario(m,c,perdida):
    inicio=now().normalize().tz_convert('UTC').to_pydatetime()
    deals=m.history_deals_get(inicio,datetime.now(timezone.utc))
    require(deals is not None,'Historial diario no verificable')
    # Cuenta dedicada: sumar pérdidas y costes negativos de negocios BUY/SELL,
    # sin contar depósitos o retiros como pérdidas de trading.
    gastos=sum(max(0,-sum(float(getattr(x,k,0)) for k in ('profit','commission','swap','fee'))) for x in deals if x.type in (m.DEAL_TYPE_BUY,m.DEAL_TYPE_SELL))
    cap=min(float(c.balance),float(c.equity),CAPITAL_TOPE)
    require(math.isfinite(gastos) and gastos+perdida<=.03*cap,'Presupuesto de pérdida diaria insuficiente')
    return gastos

def preparar_orden(m,ident,plan):
    c,_=demo(m,ident,True); flat(m)
    info=m.symbol_info(SIMBOLO)
    require(info is not None and info.trade_mode==getattr(m,'SYMBOL_TRADE_MODE_FULL',4) and int(info.filling_mode)&1,'Símbolo/FOK no disponible')
    bid,ask,_=quote(m)
    # Recalcular al último tick; la protección no se estrecha para autorizar.
    p=plan_riesgo(m,c,info,bid,ask,plan['atr_m5'],plan['direccion'])
    require(p['estado']=='VIABLE_EN_CALCULO',p['motivo'])
    require(abs(p['entrada']-plan['entrada'])<=.25*plan['atr_m5'],'Precio cambió desde análisis')
    riesgo_diario(m,c,p['perdida_estimada_usd'])
    req=dict(action=m.TRADE_ACTION_DEAL,symbol=SIMBOLO,volume=p['volumen'],type=m.ORDER_TYPE_BUY if p['direccion']=='BUY' else m.ORDER_TYPE_SELL,price=p['entrada'],sl=p['sl'],tp=p['tp'],deviation=max(1,int(.10/info.point)),magic=MAGIC,comment='AGT V2 DEMO',type_time=m.ORDER_TIME_GTC,type_filling=m.ORDER_FILLING_FOK)
    check=m.order_check(req)
    require(check is not None and check.retcode==0,'order_check rechazado: '+str(getattr(check,'retcode',None)))
    return req,p

def gestionar_posicion(m,ident,apertura,stop,report,registrar):
    # Un único envío de cierre, sólo para el ticket identificado. Nunca reintentar a ciegas.
    require(apertura is not None and apertura.retcode==m.TRADE_RETCODE_DONE,'Apertura no confirmada: revisar MT5')
    pid=int(apertura.order); require(pid>0,'Ticket no identificado')
    limite=time.monotonic()+15*60
    cierre_intentado=False
    while True:
        demo(m,ident)
        p,o=m.positions_get(),m.orders_get()
        require(p is not None and o is not None,'Estado de posición desconocido')
        require(not o,'Orden pendiente inesperada; revisar MT5')
        if not p: break
        require(len(p)==1 and p[0].magic==MAGIC and p[0].symbol==SIMBOLO and p[0].ticket==pid,'Posición inesperada; revisar MT5')
        pos=p[0]
        if not (pos.sl>0 and pos.tp>0) or stop.is_set() or time.monotonic()>=limite:
            if cierre_intentado: raise RuntimeError('Cierre ya solicitado; revisar MT5')
            demo(m,ident,True)
            bid,ask,_=quote(m); info=m.symbol_info(SIMBOLO)
            require(info is not None and int(info.filling_mode)&1,'FOK no disponible para cierre')
            buy=pos.type==m.POSITION_TYPE_BUY
            req=dict(action=m.TRADE_ACTION_DEAL,symbol=SIMBOLO,position=int(pos.ticket),volume=float(pos.volume),type=m.ORDER_TYPE_SELL if buy else m.ORDER_TYPE_BUY,price=bid if buy else ask,deviation=max(1,int(.10/info.point)),magic=MAGIC,comment='AGT V2 cierre',type_time=m.ORDER_TIME_GTC,type_filling=m.ORDER_FILLING_FOK)
            demo(m,ident,True)
            actual=m.positions_get(ticket=pid)
            require(actual is not None,'No se verificó ticket de cierre')
            if not actual: break
            require(len(actual)==1 and actual[0].magic==MAGIC and actual[0].type==pos.type and actual[0].volume==pos.volume,'Posición cambió')
            cierre_intentado=True; report['cierre_intentado']=True; registrar()
            r=m.order_send(req); report['cierre']=respuesta_mt5(r); registrar()
            require(r is not None and r.retcode==m.TRADE_RETCODE_DONE,'Cierre no confirmado; revisar MT5')
            time.sleep(1)
            flat(m); break
        stop.wait(1)
    # Esperar brevemente propagación del historial. Nunca enviar otra apertura.
    for _ in range(5):
        demo(m,ident); flat(m)
        deals=m.history_deals_get(position=pid)
        if deals:
            entradas=[d for d in deals if d.entry==m.DEAL_ENTRY_IN and d.magic==MAGIC and d.symbol==SIMBOLO]
            salidas=[d for d in deals if d.entry==m.DEAL_ENTRY_OUT and d.symbol==SIMBOLO]
            vin=sum(d.volume for d in entradas); vout=sum(d.volume for d in salidas)
            if vin>0 and abs(vin-vout)<1e-9:
                report['historial']={'entradas':len(entradas),'salidas':len(salidas),'volumen':vin,'motivos_salida':[int(x.reason) for x in salidas],'neto_usd':sum(float(getattr(d,k,0)) for d in deals for k in ('profit','commission','swap','fee'))}; registrar(); return
        time.sleep(1)
    raise RuntimeError('Historial de apertura/cierre sin conciliar; revisar MT5')

def ejecutar_sesion(motor,cliente,modelo,carpeta,modo='DIAGNOSTICO',stop=None,emit=print):
    require(modo in ('DIAGNOSTICO','INVESTIGACION','DEMO'),'Modo inválido')
    stop=stop or threading.Event(); root=Path(carpeta)
    out=root/'sesiones_v2'; out.mkdir(parents=True,exist_ok=True)
    pred=root/'predicciones_v2'; pred.mkdir(exist_ok=True)
    intentos=root/'intentos_app_v2'; intentos.mkdir(exist_ok=True)
    lock=out/'sesion.lock'; pendiente=out/'orden_pendiente_revision.json'
    ruta=out/(now().strftime('%Y%m%d_%H%M%S_')+uuid4().hex[:8]+'.json')
    report={'modo':modo,'inicio':now().isoformat(),'estado':'INICIADO','envio_orden_intentado':False,'consultas_openai':0}
    registrar=lambda:save(ruta,report)
    propio_lock=False
    try:
        with lock.open('x',encoding='utf-8') as f: f.write(ruta.name)
        propio_lock=True
        m=motor.mt5; require(m.initialize(),'MT5 no inicializado')
        _,ident=demo(m); require(not pendiente.exists(),'Existe una orden sin conciliar; revisar MT5 antes de otra sesión')
        flat(m)
        if modo=='DEMO': demo(m,ident,True)
        if modo=='DIAGNOSTICO':
            _,_,report['mercado'],_=snapshot(motor,ident); report['estado']='DIAGNOSTICO_COMPLETO'; return report
        # Evitar horizontes superpuestos incluso con las predicciones del notebook.
        for a in pred.glob('*.json'):
            prev=json.loads(a.read_text(encoding='utf-8'))
            require(now()>=pd.Timestamp(prev['fecha_objetivo']),'Aún hay un horizonte predictivo pendiente')
        require(cliente is not None,'Cliente OpenAI requerido')
        dia=now().strftime('%Y%m%d'); require(len(list(intentos.glob(dia+'_*.json')))<MAX_CONSULTAS,'Límite diario de consultas V2 alcanzado')
        fundamental=consultar_fundamental(); report['fundamental']=fundamental
        datos,tick,report['mercado'],_=snapshot(motor,ident)
        tecnico=json.loads(motor.construir_contexto_optimizado(datos,tick)); tecnico['advertencias']['noticias_disponibles']=bool(fundamental['noticias_fed'])
        contexto={'analisis_tecnico':tecnico,'analisis_fundamental':fundamental,'horizonte_prediccion_minutos':15,'modo':'INVESTIGACION_DEMO','umbral_neutral_usd':.2*report['mercado']['atr_m5']}
        envio=now(); require(-2<=(envio-pd.Timestamp(tick['fecha_tick'])).total_seconds()<=30,'Contexto fuera de vigencia')
        require(not stop.is_set(),'Sesión detenida')
        marca=intentos/(dia+'_'+envio.strftime('%H%M%S_%f')+'.json')
        with marca.open('x',encoding='utf-8') as f: json.dump({'fecha':envio.isoformat(),'sesion':ruta.name},f)
        report['consultas_openai']=1; registrar(); emit('Consultando OpenAI una vez…')
        r=cliente.responses.create(model=modelo,instructions=INSTRUCCIONES_DECISION_V2,input=json.dumps(contexto,ensure_ascii=False,allow_nan=False,separators=(',',':')),text={'format':{'type':'json_schema','name':'inteligencia_gold_v2','strict':True,'schema':ESQUEMA_DECISION_V2}},max_output_tokens=1200,store=False)
        recepcion=now(); require(r.status=='completed' and r.output_text,'Respuesta OpenAI incompleta')
        d=json.loads(r.output_text); validar_decision(d)
        ref=(recepcion+pd.Timedelta(seconds=2)).ceil('5min'); obj=ref+pd.Timedelta(minutes=15)
        tardia=(recepcion-envio).total_seconds()>60 or (recepcion-pd.Timestamp(tick['fecha_tick'])).total_seconds()>120
        record={'version':'2.0_BETA','modelo':modelo,'fecha_envio':envio.isoformat(),'fecha_respuesta':recepcion.isoformat(),'fecha_referencia':ref.isoformat(),'fecha_objetivo':obj.isoformat(),'horizonte_minutos':15,'contexto':contexto,'respuesta_ia':d,'estado_evaluacion':'RESPUESTA TARDIA' if tardia else 'PENDIENTE','tokens_entrada':r.usage.input_tokens if r.usage else None,'tokens_salida':r.usage.output_tokens if r.usage else None,'ejecucion':'INVESTIGACION; consultar informe de sesión','sesion':ruta.name}
        save(pred/(recepcion.strftime('%Y%m%d_%H%M%S_%f')+'.json'),record)
        report['prediccion']=record; registrar(); emit(d['sesgo_direccional']+' / '+d['decision']+' / '+d['incertidumbre'])
        motivo=filtro_decision(d,fundamental)
        if modo!='DEMO' or tardia or stop.is_set() or motivo:
            report['estado']='SIN_OPERACION'; report['motivo']=motivo or ('Respuesta tardía' if tardia else 'Modo investigación o detención'); return report
        plan=next(p for p in report['mercado']['planes'] if p['direccion']==d['decision'])
        require(plan['estado']=='VIABLE_EN_CALCULO',plan['motivo'])
        # Contabilizar intentos de envío de V2 por día, inclusive los inciertos.
        previos=[json.loads(a.read_text(encoding='utf-8')) for a in out.glob('*.json') if a!=pendiente and a!=ruta]
        require(sum(x.get('envio_orden_intentado',False) and str(x.get('inicio','')).startswith(now().date().isoformat()) for x in previos)<MAX_ENVIO_DIA,'Límite diario de órdenes V2 alcanzado')
        req,p=preparar_orden(m,ident,plan); report['plan_final']=p
        require(not stop.is_set(),'Sesión detenida antes del envío')
        demo(m,ident,True); flat(m)
        # Registro durable anterior a order_send. Nunca borrar salvo conciliación positiva.
        report['envio_orden_intentado']=True; report['estado']='ENVIO_PENDIENTE'; registrar()
        save(pendiente,{'sesion':ruta.name,'fecha':now().isoformat(),'magic':MAGIC})
        require(not stop.is_set(),'Detención antes de enviar: revisar marcador')
        demo(m,ident,True); flat(m)
        apertura=m.order_send(req); report['apertura']=respuesta_mt5(apertura); registrar()
        emit('Solicitud DEMO enviada; verificando posición e historial')
        gestionar_posicion(m,ident,apertura,stop,report,registrar)
        final,_=demo(m,ident); report['balance_final']=float(final.balance); report['equity_final']=float(final.equity)
        report['estado']='CICLO_DEMO_CONFIRMADO'; registrar(); pendiente.unlink(); return report
    except FileExistsError:
        report['estado']='BLOQUEADO'; report['error']='Existe una sesión activa o interrumpida; revisar antes de continuar'
    except Exception as e:
        report['estado']='REVISAR_MT5' if report['envio_orden_intentado'] else 'BLOQUEADO'; report['error']=str(e) if isinstance(e,RuntimeError) else type(e).__name__
    finally:
        report['fin']=now().isoformat(); registrar()
        if propio_lock: lock.unlink(missing_ok=True)
        emit('Estado: '+report['estado']+' | '+str(ruta))
    return report


def main():
    import tkinter as tk
    from tkinter import ttk, simpledialog, messagebox
    root=Path(__file__).resolve().parent
    win=tk.Tk(); win.title('AI Gold Trader V2.0 BETA — Exness DEMO'); win.geometry('1030x720'); win.configure(bg='#111923')
    style=ttk.Style(win); style.theme_use('clam'); style.configure('TFrame',background='#111923'); style.configure('TLabel',background='#111923',foreground='#e6e9ef',font=('Segoe UI',10)); style.configure('Title.TLabel',foreground='#dfbd69',font=('Segoe UI',22,'bold')); style.configure('TButton',font=('Segoe UI',10,'bold'),padding=8)
    head=ttk.Frame(win,padding=15); head.pack(fill='x'); ttk.Label(head,text='AI GOLD TRADER  /  V2.0 BETA',style='Title.TLabel').pack(anchor='w'); ttk.Label(head,text='Investigación | Exness DEMO exclusivamente | Una consulta y máximo una apertura por sesión').pack(anchor='w')
    controls=ttk.Frame(win,padding=10); controls.pack(fill='x'); status=tk.StringVar(value='DETENIDO — por defecto no envía órdenes'); ttk.Label(win,textvariable=status,padding=8).pack(fill='x')
    metrics=tk.StringVar(value='Balance —   Equity —   ATR M5 —   BID / ASK —'); ttk.Label(win,textvariable=metrics,padding=10).pack(fill='x')
    chart=tk.Canvas(win,bg='#182434',height=155,highlightthickness=0); chart.pack(fill='x',padx=15)
    tabs=ttk.Notebook(win); tabs.pack(fill='both',expand=True,padx=15,pady=10)
    panels={}
    for name in ('Registro','Inteligencia','Riesgo','Fundamental'):
        frame=ttk.Frame(tabs); tabs.add(frame,text=name); txt=tk.Text(frame,bg='#182434',fg='#e6e9ef',font=('Consolas',10),wrap='word'); sb=ttk.Scrollbar(frame,command=txt.yview); txt.configure(yscrollcommand=sb.set); sb.pack(side='right',fill='y'); txt.pack(fill='both',expand=True); panels[name]=txt
    q=queue.Queue(); stop=threading.Event(); worker=None
    def mostrar(panel,text,append=False):
        t=panels[panel]
        if not append:t.delete('1.0','end')
        t.insert('end',text+'\n'); t.see('end')
    def start(mode):
        nonlocal worker
        if worker and worker.is_alive(): return
        if mode=='DEMO':
            val=simpledialog.askstring('Autorización DEMO','Puede abrir una posición virtual si BUY/SELL y todos los filtros aprueban. Escribe EJECUTAR DEMO V2',parent=win)
            if val!='EJECUTAR DEMO V2': return
        key=None
        if mode!='DIAGNOSTICO':
            key=simpledialog.askstring('OpenAI','API key (solo memoria de esta sesión):',show='*',parent=win)
            if not key:return
        stop.clear(); status.set('EN EJECUCIÓN: '+mode)
        def run():
            try:
                import motor_gold as motor
                client=None
                if key:
                    from openai import OpenAI
                    client=OpenAI(api_key=key,timeout=30,max_retries=0)
                res=ejecutar_sesion(motor,client,motor.MODELO_IA,root,mode,stop,lambda x:q.put(('log',x)))
                q.put(('result',res))
            except Exception as e: q.put(('log','Error de inicio: '+type(e).__name__)); q.put(('done',None))
        worker=threading.Thread(target=run,daemon=False); worker.start()
    for label,mode in [('DIAGNÓSTICO','DIAGNOSTICO'),('PREDICCIÓN SIN ÓRDENES','INVESTIGACION'),('SESIÓN DEMO (1 máximo)','DEMO')]: ttk.Button(controls,text=label,command=lambda m=mode:start(m)).pack(side='left',padx=4)
    ttk.Button(controls,text='DETENER',command=lambda:(stop.set(),status.set('Detención solicitada; verificando estado...'))).pack(side='right',padx=4)
    def pump():
        try:
            while True:
                k,v=q.get_nowait()
                if k=='log': mostrar('Registro',str(v),True)
                elif k=='done':status.set('DETENIDO — revisar registro')
                else:
                    status.set(v['estado']+' — '+str(v.get('error',v.get('motivo',''))))
                    a=v.get('mercado',{}); metrics.set('Balance '+str(v.get('balance_final',a.get('balance','—')))+'   Equity '+str(v.get('equity_final',a.get('equity','—')))+'   ATR M5 '+str(round(a.get('atr_m5',0),3))+'   BID / ASK '+str(a.get('bid','—'))+' / '+str(a.get('ask','—')))
                    mostrar('Riesgo',json.dumps({'planes':a.get('planes',[]),'permisos':a.get('permisos',{}),'plan_final':v.get('plan_final'),'historial':v.get('historial')},indent=2,ensure_ascii=False)); mostrar('Fundamental',json.dumps(v.get('fundamental',{}),indent=2,ensure_ascii=False)); mostrar('Inteligencia',json.dumps(v.get('prediccion',{}).get('respuesta_ia',{}),indent=2,ensure_ascii=False))
                    chart.delete('all'); prices=a.get('precios_m5',[])
                    if len(prices)>1:
                        w=max(chart.winfo_width(),300); h=140; lo=min(prices); span=max(max(prices)-lo,.001); pts=[coord for i,p in enumerate(prices) for coord in (15+i*(w-30)/(len(prices)-1),10+(max(prices)-p)/span*(h-20))]; chart.create_line(*pts,fill='#dfbd69',width=2); chart.create_text(12,145,text='XAUUSDm M5 • últimas 60 velas cerradas (captura de sesión)',fill='#b6c1cf',anchor='w')
        except queue.Empty: pass
        win.after(200,pump)
    def close():
        if worker and worker.is_alive():
            stop.set(); messagebox.showwarning('Sesión activa','Se solicitó detener. No cierres MT5. Espera el informe y verifica posiciones en DEMO.'); return
        win.destroy()
    win.protocol('WM_DELETE_WINDOW',close); pump(); win.mainloop()

if __name__=='__main__': main()
