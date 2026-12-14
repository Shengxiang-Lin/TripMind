"""Exercise joint plan/replan and summary through real Gradio HTTP endpoints."""
from pathlib import Path
import sys,os,argparse,json,socket,html
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learned',action='store_true');parser.add_argument('--live',action='store_true')
    args=parser.parse_args()
    if not args.live:
        os.environ['TRIPMIND_ROUTE_PROVIDER']='local';os.environ['TRIPMIND_REALTIME_PROVIDER']='local'
    import requests
    from gradio_client import Client
    import app
    if args.learned:assert app.service.personalization_status=='learned-genup',app.service.personalization_notice
    with socket.socket() as probe:probe.bind(('127.0.0.1',0));port=probe.getsockname()[1]
    (ROOT/"reports/checks").mkdir(parents=True,exist_ok=True)
    report={}
    captured=[]
    original_plan=app.service.plan
    def capture_plan(*values,**kwargs):
        result=original_plan(*values,**kwargs);captured.append(result);return result
    app.service.plan=capture_plan
    try:
        app.launch_demo(server_name='127.0.0.1',server_port=port,share=False,prevent_thread_lock=True,quiet=True)
        url=f'http://127.0.0.1:{port}'
        session=requests.Session();session.trust_env=False
        assert session.get(url,timeout=10).status_code==200
        client=Client(url,verbose=False)
        inputs=['China','杭州','',2,1500,'CNY','18-25','couple',['photography','food','culture'],'relaxed','walking','','',
            '上海',2,1,'train',True,True]
        outputs=client.predict(*inputs,api_name='/plan')
        assert isinstance(outputs,(tuple,list)) and len(outputs)==4
        text=outputs[0]
        assert '完整行程' in text and '计划总支出' in text
        assert 'data-tm-map=' in text and 'tm-map-canvas' in text, 'Missing map payload'
        assert '午餐' in text and '住宿' in text and '城际交通' in text,text
        if args.learned:assert 'learned-genup' in text
        selected=next(p for p in app.service.pois if f'<strong>游玩 · {html.escape(p.name)}</strong>' in text)
        # Replanning is a distinct request. Offline test covers exclusions; live test
        # keeps external API usage bounded and tests repeated plan cache reuse.
        if not args.live:
            replanned=client.predict(*inputs,[selected.poi_id],api_name='/replan')
            assert '完整行程' in replanned[0] and 'data-tm-map=' in replanned[0]
            assert f'<strong>游玩 · {html.escape(selected.name)}</strong>' not in replanned[0]
            summary=client.predict(*inputs,api_name='/ai_suggest')
            assert '完整行程' in summary[1]
            report.update(replan=True,summary=True,excluded_poi=selected.poi_id)
        if args.live:
            from dataclasses import asdict
            from tripmind.trip_report import itinerary_to_markdown
            from evaluation.check_trip import validate
            result=captured[0];validate(result)
            assert result.realtime_status=='ok',result.warnings
            grounded=sum(bool(e.get('travel_from_previous',{}).get('grounded')) for d in result.days for e in d.activities if e.get('travel_from_previous'))
            assert grounded>0,'Real routing was not exercised'
            Path('reports/checks/live-itinerary.json').write_text(json.dumps(asdict(result),ensure_ascii=False,indent=2))
            Path('reports/checks/live-itinerary.md').write_text(itinerary_to_markdown(result))
            report.update(realtime=result.realtime_status,grounded_legs=grounded,costs=result.cost_breakdown,total=result.total_estimated_cost)
        prefix='live-ui' if args.live else 'ui'
        Path(f'reports/checks/{prefix}-result.html').write_text(text)
        report.update(http_status=200,plan=True,learned=args.learned,live=args.live,endpoints=['plan'] if args.live else ['plan','replan','ai_suggest'])
        Path(f'reports/checks/{prefix}-check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2))
        print('JOINT UI CHECK PASSED',json.dumps(report,ensure_ascii=False),flush=True)
    finally:app.demo.close()
if __name__=='__main__':main()
