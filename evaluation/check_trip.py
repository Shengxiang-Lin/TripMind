"""Check joint scheduling against the active catalog; no external API by default."""
from pathlib import Path
import sys,json,argparse
from dataclasses import asdict
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()
from tripmind.config import get_config
from tripmind.models import UserProfile
from tripmind.service import TripMindService
from tripmind.trip_report import itinerary_to_markdown
from tripmind.map_provider import LocalMapProvider
from tripmind.realtime import NullRealtimeProvider

def validate(result):
    assert result.planning_scope=='joint'
    assert abs(sum(result.cost_breakdown.values())-result.total_estimated_cost)<.02
    assert result.total_estimated_cost<=result.profile.budget
    assert result.accommodation['nights']==result.profile.days-1 if result.profile.days>1 else not result.accommodation
    ids=[]
    for day in result.days:
        assert day.items
        previous=None
        for event in day.activities:
            assert event['end_min']>=event['start_min']
            if previous:
                r=event.get('travel_from_previous')
                travel=r['duration_min'] if r and event['kind']!='terminal_transfer' else 0
                assert event['start_min']>=previous['end_min']+travel,(day.day,previous,event)
            previous=event
            if event['kind']=='attraction':ids.append(event['poi_id'])
    assert len(ids)==len(set(ids))

def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--learned',action='store_true');parser.add_argument('--live',action='store_true')
    parser.add_argument('--output',default='reports/checks/production-check.json');args=parser.parse_args()
    cfg=get_config()
    if not args.learned:cfg['providers']['preference']='heuristic'
    service=TripMindService(config=cfg,**({} if args.live else dict(map_provider=LocalMapProvider(),realtime_provider=NullRealtimeProvider())))
    rows=[];failures=[]
    cases=[('杭州','上海','walking') ] if args.live else [(city,origin,mode) for city in service.available_cities for origin,mode in [('', 'transit'),('北京' if city=='上海' else '上海','walking')]]
    for city,origin,mode in cases:
        try:
            profile=UserProfile(city=city,origin_city=origin,days=2,budget=6000 if city not in ['杭州','苏州'] else 1500,
                party_size=2,rooms=1,include_essentials=True,intercity_mode='auto',transport_preference=mode)
            result=service.plan(profile);validate(result)
            if args.learned:assert result.personalization_status=='learned-genup',result.warnings
            if origin:assert len(result.intercity)==2
            if args.live:assert result.realtime_status=='ok',result.warnings
            row=dict(city=city,origin=origin,mode=mode,total=result.total_estimated_cost,costs=result.cost_breakdown,
                pois=sum(len(d.items) for d in result.days),personalization=result.personalization_status,realtime=result.realtime_status)
            print('PASS',json.dumps(row,ensure_ascii=False),flush=True);rows.append(row)
            if args.live:
                Path('reports/checks/live-itinerary.json').write_text(json.dumps(asdict(result),ensure_ascii=False,indent=2))
                Path('reports/checks/live-itinerary.md').write_text(itinerary_to_markdown(result))
        except Exception as exc:
            failures.append(dict(city=city,origin=origin,error=f'{type(exc).__name__}: {exc}'))
            print('FAIL',failures[-1],flush=True)
    output=ROOT/args.output;output.parent.mkdir(parents=True,exist_ok=True)
    output.write_text(json.dumps(dict(passed=not failures,rows=rows,failures=failures),ensure_ascii=False,indent=2))
    if failures:raise SystemExit(1)
    print('JOINT PRODUCTION CHECKS PASSED',len(rows))
if __name__=='__main__':main()
