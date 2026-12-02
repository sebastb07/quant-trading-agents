"""Pruebas de integración sin MT5/OpenAI reales: python -m unittest test_agt_v2 -v"""
import unittest,tempfile,json,time,threading
from pathlib import Path
from types import SimpleNamespace as NS
from unittest.mock import patch
import pandas as pd
import ai_gold_v2 as app

class FakeMT5:
    ACCOUNT_TRADE_MODE_DEMO=0; ORDER_TYPE_BUY=0; ORDER_TYPE_SELL=1; DEAL_TYPE_BUY=0; DEAL_TYPE_SELL=1; TRADE_ACTION_DEAL=1; ORDER_TIME_GTC=0; ORDER_FILLING_FOK=0; TRADE_RETCODE_DONE=10009; SYMBOL_TRADE_MODE_FULL=4; POSITION_TYPE_BUY=0; POSITION_TYPE_SELL=1; DEAL_ENTRY_IN=0; DEAL_ENTRY_OUT=1
    def __init__(self,stop,**kw):
        self.stop=stop; self.sent=[]; self.pos=[]; self.deals=[]; self.uncertain=kw.get('uncertain',False); self.active_close=kw.get('active_close',False); self.reject_check=kw.get('reject_check',False); self.stale=kw.get('stale',False); self.real=kw.get('real',False); self.block=kw.get('block',False); self.balance=kw.get('balance',1000)
    def initialize(self):return True
    def terminal_info(self):return NS(connected=True,trade_allowed=not self.block,tradeapi_disabled=False)
    def account_info(self):return NS(login=1,server='Exness-DEMO',currency='USD',trade_mode=2 if self.real else 0,trade_allowed=True,trade_expert=True,balance=self.balance,equity=self.balance,margin_free=self.balance)
    def positions_get(self,ticket=None):return tuple(x for x in self.pos if ticket is None or x.ticket==ticket)
    def orders_get(self):return ()
    def symbol_info_tick(self,s):return NS(bid=3600,ask=3600.2,time=int(time.time()),time_msc=int((time.time()-(60 if self.stale else 0))*1000))
    def symbol_info(self,s):return NS(point=.001,trade_tick_size=.001,volume_min=.01,volume_max=100,volume_step=.01,trade_stops_level=0,trade_freeze_level=0,digits=3,trade_mode=4,filling_mode=1)
    def order_calc_profit(self,t,s,v,e,x):return (x-e)*(1 if t==0 else -1)*100*v
    def order_calc_margin(self,*a):return 1.8
    def order_check(self,r):return NS(retcode=10019 if self.reject_check else 0)
    def history_deals_get(self,*args,**kw):return tuple(self.deals)
    def order_send(self,r):
        self.sent.append(r)
        if self.uncertain:return None
        if 'position' not in r:
            self.deals.append(NS(entry=0,magic=app.MAGIC,symbol=app.SIMBOLO,volume=.01,profit=0,reason=3,type=r['type']))
            if self.active_close:
                self.pos=[NS(ticket=123,magic=app.MAGIC,symbol=app.SIMBOLO,volume=.01,sl=r['sl'],tp=r['tp'],type=r['type'])]; self.stop.set()
            else:self.deals.append(NS(entry=1,magic=app.MAGIC,symbol=app.SIMBOLO,volume=.01,profit=-1,reason=4,type=1-r['type']))
        else:
            self.pos=[];self.deals.append(NS(entry=1,magic=app.MAGIC,symbol=app.SIMBOLO,volume=.01,profit=-1,reason=3,type=r['type']))
        return NS(retcode=10009,order=123,deal=456,volume=.01,price=r['price'],comment='OK')
class FakeMotor:
    SIMBOLO=app.SIMBOLO
    def __init__(self,m,atr):self.mt5=m;self.atr=atr
    def actualizar_mercado(self):return {'M5':pd.DataFrame({'ATR':[self.atr]*2,'close':[3600,3600.1]})},{'fecha_tick':app.now().isoformat()}
    def construir_contexto_optimizado(self,*a):return json.dumps({'advertencias':{},'temporalidades':{'M5':{'ultimas_velas':[{'close':3600},{'close':3600.1}]}}})
def client(direction='WAIT',unc='MEDIA'):
    d={k:('' if p['type']=='string' else []) for k,p in app.ESQUEMA_DECISION_V2['properties'].items()};d.update(decision=direction,sesgo_direccional='BAJISTA' if direction=='SELL' else 'ALCISTA',incertidumbre=unc)
    return NS(responses=NS(create=lambda **kw:NS(status='completed',output_text=json.dumps(d),usage=NS(input_tokens=100,output_tokens=100))))
class Tests(unittest.TestCase):
    def run_case(self,mode='DEMO',direction='BUY',atr=7.23,unc='MEDIA',fund=None,**kw):
        stop=threading.Event();m=FakeMT5(stop,**kw); motor=FakeMotor(m,atr)
        with tempfile.TemporaryDirectory() as tmp,patch.object(app,'consultar_fundamental',return_value=fund or {'calendario_disponible':True,'alerta':{'Estado':'NORMAL'},'errores_fed':{},'noticias_fed':[]}),patch.object(app.time,'sleep',return_value=None):
            result=app.ejecutar_sesion(motor,client(direction,unc),'fake',tmp,mode,stop,lambda x:None)
            self.assertTrue(list((Path(tmp)/'sesiones_v2').glob('*.json')))
            return result,m.sent,(Path(tmp)/'sesiones_v2'/'orden_pendiente_revision.json').exists()
    def test_diag(self):
        r,s,_=self.run_case('DIAGNOSTICO',block=True);self.assertEqual(r['estado'],'DIAGNOSTICO_COMPLETO');self.assertEqual(r['consultas_openai'],0);self.assertFalse(s)
    def test_research(self):
        r,s,_=self.run_case('INVESTIGACION');self.assertEqual(r['estado'],'SIN_OPERACION');self.assertFalse(s)
    def test_wait(self):
        r,s,_=self.run_case(direction='WAIT');self.assertEqual(r['estado'],'SIN_OPERACION');self.assertFalse(s)
    def test_high_uncertainty(self):
        r,s,_=self.run_case(unc='ALTA');self.assertEqual(r['estado'],'SIN_OPERACION');self.assertFalse(s)
    def test_buy_sl(self):
        r,s,p=self.run_case();self.assertEqual(r['estado'],'CICLO_DEMO_CONFIRMADO');self.assertEqual(len(s),1);self.assertFalse(p)
    def test_sell_sl(self):
        r,s,p=self.run_case(direction='SELL');self.assertEqual(r['estado'],'CICLO_DEMO_CONFIRMADO');self.assertEqual(s[0]['type'],1);self.assertFalse(p)
    def test_stop_active_close(self):
        r,s,p=self.run_case(active_close=True);self.assertEqual(r['estado'],'CICLO_DEMO_CONFIRMADO');self.assertEqual(len(s),2);self.assertEqual(s[1]['position'],123);self.assertFalse(p)
    def test_real_block(self):
        r,s,_=self.run_case(real=True);self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(s);self.assertEqual(r['consultas_openai'],0)
    def test_perms_block(self):
        r,s,_=self.run_case(block=True);self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(s)
    def test_risk_block(self):
        r,s,_=self.run_case(atr=20);self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(s)
    def test_old_balance_block(self):
        r,s,_=self.run_case(balance=99.44);self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(s)
    def test_uncertain(self):
        r,s,p=self.run_case(uncertain=True);self.assertEqual(r['estado'],'REVISAR_MT5');self.assertEqual(len(s),1);self.assertTrue(p)
    def test_order_check(self):
        r,s,_=self.run_case(reject_check=True);self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(s)
    def test_stale(self):
        r,s,_=self.run_case(stale=True);self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(s)
    def test_expired(self):
        r,s,_=self.run_case(fund={'calendario_disponible':False,'alerta':{'Estado':'DATOS NO DISPONIBLES'},'errores_fed':{},'noticias_fed':[]});self.assertEqual(r['estado'],'SIN_OPERACION');self.assertFalse(s)
    def test_persistent_lock(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sesiones_v2';path.mkdir();(path/'sesion.lock').write_text('otra sesión')
            m=FakeMT5(threading.Event());r=app.ejecutar_sesion(FakeMotor(m,7.23),client(),'fake',tmp,'DEMO',emit=lambda x:None)
            self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(m.sent);self.assertTrue((path/'sesion.lock').exists())
    def test_pending_marker(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'sesiones_v2';path.mkdir();(path/'orden_pendiente_revision.json').write_text('{}')
            m=FakeMT5(threading.Event());r=app.ejecutar_sesion(FakeMotor(m,7.23),client(),'fake',tmp,'DEMO',emit=lambda x:None)
            self.assertEqual(r['estado'],'BLOQUEADO');self.assertFalse(m.sent)
    def test_overlap(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'predicciones_v2';path.mkdir();(path/'a.json').write_text(json.dumps({'fecha_objetivo':(app.now()+pd.Timedelta(minutes=10)).isoformat()}))
            m=FakeMT5(threading.Event());r=app.ejecutar_sesion(FakeMotor(m,7.23),client(),'fake',tmp,'INVESTIGACION',emit=lambda x:None)
            self.assertEqual(r['estado'],'BLOQUEADO');self.assertEqual(r['consultas_openai'],0)
    def test_budget(self):
        with tempfile.TemporaryDirectory() as tmp:
            path=Path(tmp)/'intentos_app_v2';path.mkdir()
            for i in range(app.MAX_CONSULTAS): (path/(app.now().strftime('%Y%m%d')+'_'+str(i)+'.json')).write_text('{}')
            m=FakeMT5(threading.Event());r=app.ejecutar_sesion(FakeMotor(m,7.23),client(),'fake',tmp,'INVESTIGACION',emit=lambda x:None)
            self.assertEqual(r['estado'],'BLOQUEADO');self.assertEqual(r['consultas_openai'],0)
if __name__=='__main__': unittest.main()
