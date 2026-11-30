"""Check that known POI history changes deployed category preferences."""
from pathlib import Path
from dataclasses import replace
import sys,json
ROOT=Path(__file__).resolve().parents[1];sys.path.insert(0,str(ROOT))
from tripmind.runtime import ensure_runtime
if __name__ == '__main__':
    ensure_runtime()
from tripmind.service import TripMindService
from tripmind.map_provider import LocalMapProvider
from tripmind.realtime import NullRealtimeProvider
from tripmind.models import UserProfile

def main():
    (ROOT/"reports/checks").mkdir(parents=True,exist_ok=True)
    service=TripMindService(map_provider=LocalMapProvider(),realtime_provider=NullRealtimeProvider())
    assert service.personalization_status=='learned-genup',service.personalization_notice
    museums=[p for p in service.pois if p.city=='杭州' and p.category=='museum']
    nature=[p for p in service.pois if p.city=='杭州' and p.category in {'nature','park'}]
    assert len(museums)>=2 and len(nature)>=2
    profile=UserProfile(city='杭州',interests=['culture'],travel_history=[p.name for p in museums[:3]])
    other=replace(profile,travel_history=[p.name for p in nature[:3]])
    candidates=[museums[0],nature[0]];scorer=service.ranker.scorer
    a=scorer.score_pois(profile,candidates);b=scorer.score_pois(other,candidates)
    effect=(a[0]-a[1])-(b[0]-b[1])
    assert effect>0,(a,b)
    result=dict(passed=True,model=scorer.checkpoint,museum_history=profile.travel_history,nature_history=other.travel_history,
        candidates=[p.name for p in candidates],scores_museum_history=a,scores_nature_history=b,difference_in_differences=effect)
    (ROOT/'reports/checks/service-history-check.json').write_text(json.dumps(result,ensure_ascii=False,indent=2))
    print('PERSONALIZATION SERVICE CHECK PASSED',json.dumps(result,ensure_ascii=False))
if __name__=='__main__':main()
