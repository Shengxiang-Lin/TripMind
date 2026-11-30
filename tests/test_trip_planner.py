"""Offline joint itinerary regressions, including group costs and transfers."""
from pathlib import Path
import sys,json,unittest
from dataclasses import replace
from types import SimpleNamespace
ROOT=Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT))
from tripmind.joint_planner import UnifiedTripPlanner
from tripmind.models import POI, RankedPOI, UserProfile, RouteMatrix
from tripmind.map_provider import LocalMapProvider
from tripmind.travel_catalog import TravelCatalog

def place(key,category,price=20,lon=120.16):
    return POI(key,'杭州',key,category,lon,30.25,price,45,'07:00','22:00',.5,[],[],
        source_metadata={'source_payload':{'cuisine':'本地菜','recommendedfood':'示例'}})

class Catalog:
    def __init__(self):
        self.hotels=[place('hotel','hotel',200)]
        self.restaurants=[place('food1','restaurant'),place('food2','restaurant',25),place('food3','restaurant',30)]
    def options(self,origin,destination,mode):
        if mode=='flight':return []
        incoming=origin=='上海'
        return [dict(record_key='in' if incoming else 'out',origin_city=origin,destination_city=destination,
            origin=origin+'站',destination=destination+'站',departure_min=420 if incoming else 1200,
            arrival_min=540 if incoming else 1320,duration_min=120,cost_per_person=80,mode='train',service_id='G1',source='fixture')]
    def terminal(self,name,city,center):return place(name,'terminal',0)

class Unreachable(LocalMapProvider):
    def matrix(self,pois,mode='walking'):
        n=len(pois)
        return RouteMatrix([p.name for p in pois],[[0 if i==j else None for j in range(n)] for i in range(n)],
            [[0 if i==j else None for j in range(n)] for i in range(n)],'fixture',True)

class JointTests(unittest.TestCase):
    def setUp(self):
        self.catalog=Catalog();self.planner=UnifiedTripPlanner(LocalMapProvider(),self.catalog)
        self.ranked=[RankedPOI(place('poi'+str(i),'museum' if i%2 else 'park',30),1-i*.01,[]) for i in range(15)]
        self.profile=UserProfile(city='杭州',origin_city='上海',days=2,budget=3000,party_size=2,rooms=1,
            include_essentials=True,transport_preference='transit',start_date='2026-12-10')
    def check(self,result,profile):
        self.assertAlmostEqual(sum(result.costs.values()),sum(d.estimated_cost for d in result.days),places=2)
        self.assertLessEqual(sum(result.costs.values()),profile.budget)
        seen=set()
        for day in result.days:
            self.assertTrue(day.items)
            previous=None
            for e in day.activities:
                self.assertGreaterEqual(e['end_min'],e['start_min'])
                if previous:
                    travel=e.get('travel_from_previous')
                    duration=travel['duration_min'] if travel and e['kind']!='terminal_transfer' else 0
                    self.assertGreaterEqual(e['start_min'],previous['end_min']+duration)
                previous=e
                if e['kind'] in {'attraction','meal'}:self.assertAlmostEqual(e['cost'],e['unit_price']*profile.party_size)
                if e['kind'] in {'hotel_checkin','hotel_return'}:self.assertLessEqual(e['end_min'],1290)
                if e['kind']=='attraction':
                    self.assertNotIn(e['poi_id'],seen);seen.add(e['poi_id'])
    def test_round_trip_group_costs_and_night_dates(self):
        r=self.planner.plan(self.profile,self.ranked);self.check(r,self.profile)
        self.assertEqual(r.costs['intercity'],320);self.assertEqual(r.hotel['nights'],1)
        self.assertEqual(r.hotel['checkout_date'],'2026-12-11')
        self.assertEqual(len(r.intercity),2)
        self.assertTrue(all(e['end_min']<=540 or e['kind'] in {'intercity','arrival_buffer'} or e['start_min']>=560 for e in r.days[0].activities))
    def test_rooms_and_nights(self):
        p=replace(self.profile,days=3,rooms=2,budget=5000)
        r=self.planner.plan(p,self.ranked);self.check(r,p)
        self.assertEqual(r.costs['accommodation'],800)
    def test_one_day_has_no_hotel(self):
        p=replace(self.profile,days=1)
        r=self.planner.plan(p,self.ranked);self.check(r,p);self.assertFalse(r.hotel)
    def test_one_way_and_local(self):
        for p in [replace(self.profile,return_trip=False),replace(self.profile,origin_city='')]:
            r=self.planner.plan(p,self.ranked);self.check(r,p)
            self.assertEqual(len(r.intercity),1 if p.origin_city else 0)
    def test_insufficient_budget_is_explicit(self):
        with self.assertRaisesRegex(ValueError,'预算'):self.planner.plan(replace(self.profile,budget=10),self.ranked)
    def test_unreachable_not_treated_as_zero(self):
        with self.assertRaises(ValueError):UnifiedTripPlanner(Unreachable(),self.catalog).plan(self.profile,self.ranked)
    def test_missing_meals_and_missing_route_fail(self):
        self.catalog.restaurants=[]
        with self.assertRaisesRegex(ValueError,'餐厅'):self.planner.plan(self.profile,self.ranked)
        self.catalog=Catalog();self.planner=UnifiedTripPlanner(LocalMapProvider(),self.catalog)
        with self.assertRaisesRegex(ValueError,'班次'):self.planner.plan(replace(self.profile,intercity_mode='flight'),self.ranked)
    def test_invalid_party_and_blocked(self):
        with self.assertRaises(ValueError):self.planner.plan(replace(self.profile,party_size=0),self.ranked)
        blocked={self.ranked[0].poi.name};r=self.planner.plan(self.profile,self.ranked,blocked)
        self.assertFalse(any(i.poi.name in blocked for d in r.days for i in d.items))
    def test_final_transfer_reserves_activity_gap(self):
        class ThirtyMinuteMap(LocalMapProvider):
            def matrix(self, pois, mode='walking'):
                matrix = super().matrix(pois, mode)
                for i in range(len(pois)):
                    for j in range(len(pois)):
                        if i != j: matrix.durations_min[i][j] = 30
                return matrix
        daytime = [RankedPOI(replace(place('day'+str(i), 'museum' if i%2 else 'park'),
                    opening_time='09:00', closing_time='18:00'), .5, []) for i in range(8)]
        late = RankedPOI(replace(place('late', 'night_view'), opening_time='20:20',
                    closing_time='22:00', recommended_duration=20), 1., [])
        profile = replace(self.profile, origin_city='', pace='intensive')
        result = UnifiedTripPlanner(ThirtyMinuteMap(), self.catalog).plan(profile, [late, *daytime])
        self.check(result, profile)
        self.assertNotIn('late', [item.poi.poi_id for item in result.days[0].items])

    def test_overnight_source_and_zero_price_rejected(self):
        c=TravelCatalog.__new__(TravelCatalog)
        row=dict(From='上海虹桥国际机场',To='北京首都国际机场',BeginTime='23:30',EndTime='01:00',Duration=1.5,Cost=500,FlightID='F1')
        t=c._transport(row,'f','flights');self.assertEqual(t['arrival_min'],1500)
        with self.assertRaises(ValueError):c._transport(dict(row,Cost=0),'f','flights')

if __name__=='__main__':unittest.main(verbosity=2)
